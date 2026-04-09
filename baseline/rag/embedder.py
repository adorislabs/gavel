"""
embedder.py
-----------
Builds a FAISS index from the training pool of discharge summaries.
Uses sentence-transformers locally -- no API calls for this part.
"""
import os
import sys
import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config


def load_training_pool():
    """
    Load discharge summaries from the repo's drg_samples.csv.
    These are the N-shot examples from the paper -- we treat them
    as our 'training set' for retrieval.
    """
    import pandas as pd

    df = pd.read_csv(config.DRG_SAMPLES)

    # filter to N_shot examples only (not test rows)
    df_train = df[df["sample_type"] == "N_shot"].copy()

    # cast drg_code to int (csv sometimes reads as float)
    df_train["drg_code"] = df_train["drg_code"].astype(int)

    # also filter to our top-K codes
    drg30 = pd.read_csv(config.DRG30_CSV)
    top_codes = drg30["drg_code"].tolist()[:config.TOP_K_CODES]
    df_train = df_train[df_train["drg_code"].isin(top_codes)]

    # deduplicate -- same summary can appear as N_shot for different test samples
    df_train = df_train.drop_duplicates(subset=["discharge_summary"]).reset_index(drop=True)

    texts = df_train["discharge_summary"].tolist()
    codes = df_train["drg_code"].tolist()

    print(f"loaded {len(texts)} unique training summaries across {len(set(codes))} DRG codes")
    return texts, codes


def build_index(texts, codes):
    """
    Encode all training texts and build a FAISS index.
    Saves the index + metadata so we don't have to redo this.
    """
    print(f"loading embedding model: {config.EMBEDDING_MODEL}")
    model = SentenceTransformer(config.EMBEDDING_MODEL)

    print("encoding training summaries...")
    embeddings = model.encode(texts, show_progress_bar=True, batch_size=32)
    embeddings = np.array(embeddings, dtype="float32")

    # L2 normalize for cosine similarity via inner product
    faiss.normalize_L2(embeddings)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)  # inner product = cosine after normalization
    index.add(embeddings)

    # save everything
    faiss.write_index(index, config.FAISS_INDEX_PATH)
    np.save(config.EMBEDDINGS_CACHE, embeddings)

    metadata = [{"text": t, "drg_code": c} for t, c in zip(texts, codes)]
    with open(config.METADATA_CACHE, "w") as f:
        json.dump(metadata, f)

    print(f"FAISS index built: {index.ntotal} vectors, dim={dim}")
    print(f"saved to {config.FAISS_INDEX_PATH}")
    return index, metadata


def build_or_load():
    """build the index if it doesn't exist, otherwise load it"""
    if (os.path.exists(config.FAISS_INDEX_PATH) and
        os.path.exists(config.METADATA_CACHE)):
        print("loading existing FAISS index...")
        index = faiss.read_index(config.FAISS_INDEX_PATH)
        with open(config.METADATA_CACHE, "r") as f:
            metadata = json.load(f)
        print(f"loaded index with {index.ntotal} vectors")
        return index, metadata
    else:
        texts, codes = load_training_pool()
        return build_index(texts, codes)


if __name__ == "__main__":
    texts, codes = load_training_pool()
    build_index(texts, codes)
