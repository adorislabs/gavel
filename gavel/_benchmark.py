"""Benchmark: gemini-2.5-flash (thinking) vs gemini-2.0-flash (non-thinking)"""
import os, time, sys
sys.path.insert(0, os.path.dirname(__file__))
from dotenv import load_dotenv
load_dotenv()
from google import genai

client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])

PROMPT = """Given this discharge summary excerpt, predict the DRG code.

CHIEF COMPLAINT: 75-year-old male with worsening shortness of breath.
HISTORY: Known CHF with EF 25%, COPD, Type 2 DM, CKD stage 3.
HOSPITAL COURSE: Admitted for acute decompensated heart failure. IV diuretics given.
Labs: BNP 2400, Cr 2.1 (baseline 1.5).

Respond with JSON: {"predicted_codes": [291], "reasoning": "..."}"""

for model_name in ["gemini-2.0-flash", "gemini-2.5-flash"]:
    times = []
    for trial in range(3):
        t0 = time.time()
        resp = client.models.generate_content(
            model=model_name,
            contents=PROMPT,
            config={"temperature": 0.1, "max_output_tokens": 1024},
        )
        elapsed = time.time() - t0
        times.append(elapsed)
        print(f"  {model_name} trial {trial}: {elapsed:.2f}s")
    avg = sum(times) / len(times)
    print(f"  → {model_name} avg: {avg:.2f}s")
    print(f"    Response preview: {resp.text[:120]}...")
    print()
