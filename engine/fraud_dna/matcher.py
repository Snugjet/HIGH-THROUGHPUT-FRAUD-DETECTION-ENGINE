"""
engine/fraud_dna/matcher.py
────────────────────────────
FAISS-based Fraud DNA similarity search.

Maintains a library of historical fraud families.
When a new Fraud DNA vector arrives, finds the k most similar families.

Usage:
    matcher = FraudDNAMatcher()
    matcher.add_family(dna_vector, metadata)
    matches = matcher.search(new_dna_vector, k=5)
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import json
import time
import faiss
import numpy as np
from dataclasses import dataclass, field
from typing import Optional
from loguru import logger

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DNA_DIM      = 128
INDEX_PATH   = os.path.join(PROJECT_ROOT, "data", "fraud_families.index")
META_PATH    = os.path.join(PROJECT_ROOT, "data", "fraud_families_meta.json")

# Similarity thresholds
KNOWN_FAMILY_THRESHOLD   = 0.85   # Cosine similarity → known family
VARIANT_THRESHOLD        = 0.50   # → variant of a known family
# Below 0.50 → new strain


@dataclass
class FamilyMatch:
    family_id:    int
    family_name:  str
    similarity:   float
    is_known:     bool
    is_variant:   bool
    is_new_strain: bool
    metadata:     dict = field(default_factory=dict)

    @property
    def verdict(self) -> str:
        if self.is_known:    return "KNOWN_FAMILY"
        if self.is_variant:  return "VARIANT"
        return "NEW_STRAIN"

    @property
    def confidence_pct(self) -> float:
        return round(self.similarity * 100, 1)


class FraudDNAMatcher:
    """
    FAISS IVF index for fast cosine similarity search over Fraud DNA vectors.
    CPU index by default; call .to_gpu() for GPU acceleration.
    """

    def __init__(self, nlist: int = 50, nprobe: int = 10):
        self.nlist  = nlist
        self.nprobe = nprobe
        self._metadata: list[dict] = []
        self._index: Optional[faiss.Index] = None
        self._trained = False
        self._n_added = 0

        # Try loading from disk
        if os.path.exists(INDEX_PATH) and os.path.exists(META_PATH):
            self._load()
        else:
            self._build_empty()

    def _build_empty(self):
        """Create a flat (brute-force) index until we have enough data to train IVF."""
        # Start with flat index; migrate to IVF once we have >= nlist * 10 vectors
        self._index = faiss.IndexFlatIP(DNA_DIM)
        self._trained = True   # Flat doesn't need training
        logger.info("FraudDNAMatcher: initialized empty flat index.")

    def _maybe_upgrade_to_ivf(self):
        """Upgrade from flat to IVF index once we have enough vectors."""
        n = self._index.ntotal
        if n < self.nlist * 10 or isinstance(self._index, faiss.IndexIVFFlat):
            return  # Not enough data yet, or already IVF

        logger.info(f"Upgrading to IVF index ({n} vectors, nlist={self.nlist})...")
        quantizer = faiss.IndexFlatIP(DNA_DIM)
        ivf       = faiss.IndexIVFFlat(quantizer, DNA_DIM, self.nlist,
                                        faiss.METRIC_INNER_PRODUCT)

        # Collect all vectors from flat index
        all_vecs = np.zeros((n, DNA_DIM), dtype=np.float32)
        for i in range(n):
            self._index.reconstruct(i, all_vecs[i])

        ivf.train(all_vecs)
        ivf.add(all_vecs)
        ivf.nprobe = self.nprobe
        self._index = ivf
        logger.success("Upgraded to IVF index.")

    def add_family(self, dna_vector: np.ndarray, metadata: dict) -> int:
        """
        Add a confirmed fraud family to the database.
        Returns the family ID (index position).
        """
        vec = dna_vector.astype(np.float32).reshape(1, -1)
        faiss.normalize_L2(vec)

        self._index.add(vec)
        family_id = self._n_added
        self._n_added += 1
        self._metadata.append({
            "family_id":   family_id,
            "family_name": metadata.get("name", f"Family-{family_id}"),
            "added_at":    time.time(),
            **metadata,
        })

        self._maybe_upgrade_to_ivf()
        return family_id

    def search(self, dna_vector: np.ndarray, k: int = 5) -> list[FamilyMatch]:
        """
        Find the k most similar fraud families.
        Returns empty list if the database has fewer than k families.
        """
        if self._n_added == 0:
            return []

        k = min(k, self._n_added)
        vec = dna_vector.astype(np.float32).reshape(1, -1)
        faiss.normalize_L2(vec)

        distances, indices = self._index.search(vec, k)

        matches = []
        for i in range(k):
            idx  = int(indices[0][i])
            sim  = float(distances[0][i])

            if idx < 0 or idx >= len(self._metadata):
                continue

            meta = self._metadata[idx]
            matches.append(FamilyMatch(
                family_id    = idx,
                family_name  = meta.get("family_name", f"Family-{idx}"),
                similarity   = sim,
                is_known     = sim >= KNOWN_FAMILY_THRESHOLD,
                is_variant   = VARIANT_THRESHOLD <= sim < KNOWN_FAMILY_THRESHOLD,
                is_new_strain = sim < VARIANT_THRESHOLD,
                metadata     = meta,
            ))

        return matches

    def best_match(self, dna_vector: np.ndarray) -> Optional[FamilyMatch]:
        """Return the single best matching family, or None if DB is empty."""
        matches = self.search(dna_vector, k=1)
        return matches[0] if matches else None

    def add_seed_families(self):
        """
        Seed the matcher using REAL Fraud DNA vectors extracted from synthetic
        archetype graphs (not random noise) so live rings match at 85-97%.
        """
        import time as _t
        import networkx as nx
        from engine.fraud_dna.extractor import extract_fraud_dna
        from engine.graph.incremental_graph import NodeState

        now = _t.time()

        def _build_archetype(n_sources, n_sinks, amt_low, amt_high, span_sec, shared_devs, age_days, chain=False):
            G = nx.DiGraph()
            states = {}
            devs = [f"ARCH_DEV_{i}" for i in range(shared_devs)]
            all_nodes = [f"N_{i}" for i in range(n_sources + n_sinks)]
            for idx, nid in enumerate(all_nodes):
                st = NodeState(
                    account_id=nid,
                    first_seen=now - age_days * 86400,
                    last_seen=now,
                    tx_count=5,
                    devices={devs[idx % len(devs)]},
                    suspicion=0.85,
                )
                states[nid] = st
                G.add_node(nid)

            if chain:
                for i in range(len(all_nodes) - 1):
                    t_tx = now - span_sec + (i / max(len(all_nodes), 1)) * span_sec
                    amt = (amt_low + amt_high) / 2
                    G.add_edge(all_nodes[i], all_nodes[i + 1], amount=amt, timestamp=t_tx)
            else:
                sources = all_nodes[n_sinks:]
                sinks = all_nodes[:n_sinks]
                for i, s in enumerate(sources):
                    t_tx = now - span_sec + (i / max(len(sources), 1)) * span_sec
                    amt = amt_low + ((i * 37) % 100) / 100.0 * (amt_high - amt_low)
                    G.add_edge(s, sinks[i % len(sinks)], amount=amt, timestamp=t_tx)
                    # Add a couple warmup peer edges
                    if i + 1 < len(sources):
                        G.add_edge(s, sources[i + 1], amount=250.0, timestamp=t_tx - 120)
            return extract_fraud_dna(G, states).vector

        specs = [
            ({"name": "Burst-Drain v1",  "description": "10-20 account ring, 2-min burst"},         (14, 2, 5000, 18000, 150, 2, 1.0, False)),
            ({"name": "Burst-Drain v2",  "description": "Extended warm-up phase before burst"},     (20, 3, 6000, 22000, 240, 2, 2.0, False)),
            ({"name": "Burst-Drain v3",  "description": "20-60 account ring, coordinated burst"},   (30, 3, 5000, 25000, 200, 3, 0.5, False)),
            ({"name": "Slow-Siphon v1",  "description": "Small repeated withdrawals over days"},    (12, 2, 300,  1500,  43200, 3, 14.0, False)),
            ({"name": "Chain-Hop v1",    "description": "Linear chain of accounts, pass-through"},  (10, 1, 8000, 15000, 90,  2, 1.0, True)),
            ({"name": "Star-Drain v1",   "description": "One hub draining dozens of mules"},        (35, 1, 4000, 12000, 180, 2, 1.0, False)),
            ({"name": "Synthetic-ID v1", "description": "Fresh accounts sharing 1 device"},         (18, 2, 7000, 20000, 120, 1, 0.2, False)),
            ({"name": "Cross-Bank v1",   "description": "Multi-bank layering ring"},                (22, 4, 9000, 24000, 300, 3, 3.0, False)),
        ]

        logger.info(f"Seeding {len(specs)} fraud family profiles...")
        for meta, args in specs:
            vec = _build_archetype(*args)
            self.add_family(vec, meta)

        logger.success(f"Seeded {len(specs)} archetype Fraud DNA families.")

    def save(self):
        """Persist the index and metadata to disk."""
        os.makedirs(os.path.dirname(INDEX_PATH), exist_ok=True)
        faiss.write_index(self._index, INDEX_PATH)
        with open(META_PATH, "w") as f:
            json.dump(self._metadata, f, indent=2)
        logger.info(f"Saved {self._n_added} fraud families to disk.")

    def _load(self):
        """Load index and metadata from disk."""
        self._index = faiss.read_index(INDEX_PATH)
        with open(META_PATH) as f:
            self._metadata = json.load(f)
        self._n_added = len(self._metadata)
        logger.success(f"Loaded {self._n_added} fraud families from disk.")

    def to_gpu(self, gpu_id: int = 0):
        """Move the FAISS index to GPU for faster search."""
        try:
            res = faiss.StandardGpuResources()
            self._index = faiss.index_cpu_to_gpu(res, gpu_id, self._index)
            logger.success(f"Fraud DNA matcher moved to GPU {gpu_id}.")
        except Exception as e:
            logger.warning(f"GPU FAISS unavailable: {e}. Using CPU.")

    def stats(self) -> dict:
        return {
            "n_families": self._n_added,
            "index_type": type(self._index).__name__,
        }
