"""Test: gemini-2.5-flash with thinking disabled (budget_tokens=0)"""
import os, time, sys
sys.path.insert(0, os.path.dirname(__file__))
from dotenv import load_dotenv
load_dotenv()
from google import genai
from google.genai import types

client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])

PROMPT = """Given this discharge summary excerpt, predict the DRG code.

CHIEF COMPLAINT: 75-year-old male with worsening shortness of breath.
HISTORY: Known CHF with EF 25%, COPD, Type 2 DM, CKD stage 3.
HOSPITAL COURSE: Admitted for acute decompensated heart failure. IV diuretics given.
Labs: BNP 2400, Cr 2.1 (baseline 1.5).

Respond with JSON: {"predicted_codes": [291], "reasoning": "..."}"""

# gemini-2.5-flash with thinking=0
times = []
for trial in range(3):
    t0 = time.time()
    resp = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=PROMPT,
        config=types.GenerateContentConfig(
            temperature=0.1,
            max_output_tokens=1024,
            thinking_config=types.ThinkingConfig(thinking_budget=0),
        ),
    )
    elapsed = time.time() - t0
    times.append(elapsed)
    print(f"  2.5-flash (no-think) trial {trial}: {elapsed:.2f}s")
avg = sum(times) / len(times)
print(f"  → avg: {avg:.2f}s")
print(f"    Response: {resp.text[:150]}...")
