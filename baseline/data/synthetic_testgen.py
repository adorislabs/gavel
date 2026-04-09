"""
synthetic_testgen.py
--------------------
Generates synthetic discharge summaries for the demo.
Since we don't have MIMIC-IV access, we use Gemini to create
realistic-ish test cases for our top-K DRG codes.

These are obviously NOT real clinical data -- purely for
demonstration purposes.
"""
import os
import sys
import json
import random

# so we can import config from parent
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config

from google import genai

client = genai.Client(api_key=config.GOOGLE_API_KEY)


def load_top_k_codes():
    """grab the top K drg codes + their guideline descriptions"""
    import pandas as pd

    drg30 = pd.read_csv(config.DRG30_CSV)
    top_codes = drg30["drg_code"].tolist()[:config.TOP_K_CODES]

    with open(config.DRG_GUIDELINES, "r") as f:
        all_guidelines = json.load(f)

    guidelines_map = {g["drg_code"]: g["description"] for g in all_guidelines}

    result = []
    for code in top_codes:
        desc = guidelines_map.get(code, f"DRG code {code}")
        result.append({"drg_code": code, "description": desc})

    return result


def generate_batch(codes_with_desc, n_per_code=5):
    """
    ask gemini to generate n_per_code synthetic discharge summaries
    for each DRG code. returns list of {discharge_summary, drg_code}.
    """
    samples = []

    for item in codes_with_desc:
        code = item["drg_code"]
        desc = item["description"]

        prompt = f"""You are a medical data scientist creating synthetic hospital discharge summaries for a research demo.
Generate {n_per_code} realistic but entirely fictional discharge summaries that would be classified under MS-DRG code {code}.

DRG {code} description: {desc}

Requirements:
- Each summary should be 150-300 words
- Include realistic medical terminology, diagnoses, procedures, medications
- Vary the patient demographics (age, sex)
- Include typical sections: chief complaint, history, hospital course, discharge diagnosis
- Make them distinct from each other
- Do NOT include the DRG code in the text itself

Return ONLY a JSON array of strings, each string being one discharge summary. No markdown, no explanation."""

        try:
            resp = client.models.generate_content(
                model=config.MODEL_FLASH,
                contents=prompt,
            )
            text = resp.text.strip()
            # sometimes gemini wraps in ```json ... ```
            if text.startswith("```"):
                text = text.split("```")[1]
                if text.startswith("json"):
                    text = text[4:]
            summaries = json.loads(text)

            for s in summaries:
                samples.append({
                    "discharge_summary": s,
                    "drg_code": code,
                })
            print(f"  generated {len(summaries)} samples for DRG {code}")
        except Exception as e:
            print(f"  ERROR generating for DRG {code}: {e}")
            continue

    return samples


def generate_synthetic_test(output_path=None):
    if output_path is None:
        output_path = config.SYNTHETIC_TEST

    codes = load_top_k_codes()
    n_per = max(1, config.N_SYNTHETIC // len(codes))
    print(f"generating {n_per} synthetic summaries for each of {len(codes)} DRG codes...")

    samples = generate_batch(codes, n_per_code=n_per)
    random.shuffle(samples)

    with open(output_path, "w") as f:
        json.dump(samples, f, indent=2)

    print(f"\nsaved {len(samples)} synthetic test cases to {output_path}")
    return samples


if __name__ == "__main__":
    generate_synthetic_test()
