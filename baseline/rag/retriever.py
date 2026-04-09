"""
retriever.py
------------
Given a test discharge summary, retrieves the N most similar
training examples from the FAISS index.

This is the 'dynamic in-context learning' part from the paper --
instead of random examples, we pick the ones closest to the input.
"""
import os
import sys
import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config


class DynamicRetriever:
    def __init__(self):
        self.model = SentenceTransformer(config.EMBEDDING_MODEL)
        self.index = faiss.read_index(config.FAISS_INDEX_PATH)

        with open(config.METADATA_CACHE, "r") as f:
            self.metadata = json.load(f)

        print(f"retriever ready: {self.index.ntotal} training examples in index")

    def retrieve(self, query_text, n=None):
        """
        find the n most similar training examples for a given query.
        returns list of dicts: [{text, drg_code, similarity}, ...]
        """
        if n is None:
            n = config.N_SHOTS

        # clamp to what we actually have
        n = min(n, self.index.ntotal)

        vec = self.model.encode([query_text])
        vec = np.array(vec, dtype="float32")
        faiss.normalize_L2(vec)

        scores, indices = self.index.search(vec, n)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            m = self.metadata[idx]
            results.append({
                "discharge_summary": m["text"],
                "drg_code": m["drg_code"],
                "similarity": float(score),
            })

        return results


if __name__ == "__main__":
    # quick smoke test
    r = DynamicRetriever()
    test_query = "Patient admitted with chest pain, troponin elevated, underwent cardiac catheterization."
    hits = r.retrieve(test_query, n=5)
    for h in hits:
        print(f"  DRG {h['drg_code']} (sim={h['similarity']:.3f}): {h['discharge_summary'][:80]}...")
