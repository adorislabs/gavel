"""
guideline_gen.py
----------------
Demonstrates the meta-prompt step from the paper:
Take raw DRG code definitions and expand them into
classification guidelines using an LLM.

The repo already ships pre-generated guidelines (drg_guidelines.json),
so in practice we just load those. But this script shows how you'd
generate them from scratch.
"""
import os
import sys
import json

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config

from google import genai

client = genai.Client(api_key=config.GOOGLE_API_KEY)


def load_drg_definitions():
    """
    pull the raw DRG definitions from the CMS dissection CSV.
    each row has a DRG code + short description phrase.
    """
    import pandas as pd

    df = pd.read_csv(config.DRG_DISSECT_CSV)
    drg30 = pd.read_csv(config.DRG30_CSV)
    top_codes = drg30["drg_code"].tolist()[:config.TOP_K_CODES]

    defs = []
    for _, row in df.iterrows():
        code = int(row["DRG"])
        if code in top_codes:
            defs.append({
                "drg_code": code,
                "raw_description": row["Description"],
            })

    # deduplicate
    seen = set()
    unique = []
    for d in defs:
        if d["drg_code"] not in seen:
            seen.add(d["drg_code"])
            unique.append(d)

    return unique


def generate_guidelines(definitions):
    """
    meta-prompt: take each DRG definition and expand it into
    a classification guideline paragraph. this is what the paper does
    in the 'guideline learning' step.
    """
    # batch them up to avoid too many API calls
    batch_text = "\n".join([
        f"- DRG {d['drg_code']}: {d['raw_description']}"
        for d in definitions
    ])

    prompt = f"""You are a medical coding expert. Below are MS-DRG code definitions 
(short phrases from the CMS definitions manual). For each one, write a concise 
classification guideline (2-4 sentences) that would help someone determine whether 
a hospital discharge summary belongs to that DRG code.

Focus on:
- Key clinical indicators to look for in discharge summaries
- How to distinguish this code from similar ones
- The role of CC/MCC status

DRG definitions:
{batch_text}

Return a JSON array of objects with "drg_code" (integer) and "description" (string).
No markdown wrapping. Just the JSON."""

    resp = client.models.generate_content(
        model=config.MODEL_FLASH,
        contents=prompt,
    )

    text = resp.text.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]

    return json.loads(text)


def load_existing_guidelines():
    """just load what the repo already provides"""
    with open(config.DRG_GUIDELINES, "r") as f:
        all_g = json.load(f)

    import pandas as pd
    drg30 = pd.read_csv(config.DRG30_CSV)
    top_codes = set(drg30["drg_code"].tolist()[:config.TOP_K_CODES])

    filtered = [g for g in all_g if g["drg_code"] in top_codes]
    print(f"loaded {len(filtered)} guidelines for our top-{config.TOP_K_CODES} codes")
    return filtered


if __name__ == "__main__":
    # show both approaches
    print("=== existing guidelines (from repo) ===")
    existing = load_existing_guidelines()
    for g in existing[:3]:
        print(f"  DRG {g['drg_code']}: {g['description'][:100]}...")

    print("\n=== generating fresh guidelines via meta-prompt ===")
    defs = load_drg_definitions()
    print(f"found {len(defs)} DRG definitions for top-{config.TOP_K_CODES}")

    fresh = generate_guidelines(defs)
    for g in fresh[:3]:
        print(f"  DRG {g['drg_code']}: {g['description'][:100]}...")
