"""
config.py
---------
Central configuration for the DRG prediction pipeline.
All model settings, file paths, and experiment hyperparameters live here.
"""
import os
from dotenv import load_dotenv

load_dotenv()

# ---- Gemini ----
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
MODEL_FLASH   = "gemini-2.5-flash"    # single model for all tasks: guidelines, synth data, predictions
MODEL_PREDICT = MODEL_FLASH            # alias kept so pipeline code reads naturally

# ---- Data paths ----
DATA_DIR        = os.path.join(os.path.dirname(__file__), "data")
DRG30_CSV       = os.path.join(DATA_DIR, "DRG30.csv")
DRG_DISSECT_CSV = os.path.join(DATA_DIR, "drg_34_dissection.csv")
DRG_GUIDELINES  = os.path.join(DATA_DIR, "drg_guidelines.json")
DRG_SAMPLES     = os.path.join(DATA_DIR, "drg_samples.csv")
SYNTHETIC_TEST  = os.path.join(DATA_DIR, "synthetic_test.json")

# ---- RAG ----
EMBEDDING_MODEL   = "all-MiniLM-L6-v2"    # sentence-transformers
FAISS_INDEX_PATH  = os.path.join(DATA_DIR, "faiss_index.bin")
EMBEDDINGS_CACHE  = os.path.join(DATA_DIR, "embeddings_cache.npy")
METADATA_CACHE    = os.path.join(DATA_DIR, "metadata_cache.json")

# ---- Experiment ----
TOP_K_CODES    = 10          # DRG codes in scope (paper used 30)
N_SHOTS        = 20          # many-shot examples per prediction (same as paper)
TOP_K_PREDICT  = 3           # predict top-k DRG codes per sample
N_SYNTHETIC    = 50          # number of synthetic test cases to generate
