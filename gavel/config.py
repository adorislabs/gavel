"""
config.py — GAVEL pipeline configuration
"""
import os
from dotenv import load_dotenv

load_dotenv()

# ---- API Keys ----
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")

# ---- Target code set ----
# These are the 10 DRG codes in our evaluation scope.
# M3 will only PROVE codes in this set.
TARGET_CODES = {291, 292, 378, 392, 470, 603, 683, 690, 871, 885}

# ---- Models ----
# M1 Proposer: ideally GPT-4o, falls back to Gemini
PROPOSER_MODEL = "gemini-2.5-flash"
# M2 Critique: ideally Claude, falls back to Gemini
CRITIQUE_MODEL = "gemini-2.5-flash"

# ---- Paths (reuse RP1 baseline data) ----
RP1_DIR = os.path.join(os.path.dirname(__file__), "..", "baseline")
DATA_DIR = os.path.join(RP1_DIR, "data")

DRG30_CSV = os.path.join(DATA_DIR, "DRG30.csv")
DRG_GUIDELINES = os.path.join(DATA_DIR, "drg_guidelines.json")
DRG_SAMPLES = os.path.join(DATA_DIR, "drg_samples.csv")
SYNTHETIC_TEST = os.path.join(DATA_DIR, "synthetic_test.json")
FAISS_INDEX_PATH = os.path.join(DATA_DIR, "faiss_index.bin")
METADATA_CACHE = os.path.join(DATA_DIR, "metadata_cache.json")

# ---- Output ----
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---- Experiment ----
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
TOP_K_CODES = 10
N_SHOTS = 20
TOP_K_PREDICT = 3
MAX_ADVERSARIAL_ROUNDS = 2  # M1↔M2 debate rounds before M4 decides
