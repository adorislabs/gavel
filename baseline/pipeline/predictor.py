"""
predictor.py
------------
Calls Gemini 2.5 Flash with the assembled prompt to predict DRG codes.
Handles the API call, response parsing, and retry logic.
"""
import os
import sys
import json
import time
import re

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config

from google import genai
from google.genai import types

client = genai.Client(api_key=config.GOOGLE_API_KEY)


def parse_drg_response(text):
    """
    try to extract the predicted DRG codes from gemini's response.
    the prompt asks for {"drg_code": [int, int, ...]},
    but LLMs don't always follow format perfectly.
    """
    text = text.strip()

    def _extract_codes(obj):
        if isinstance(obj, dict) and "drg_code" in obj:
            codes = obj["drg_code"]
            if isinstance(codes, list):
                return [int(c) for c in codes]
            return [int(codes)]
        return None

    # try direct json parse first
    try:
        result = _extract_codes(json.loads(text))
        if result:
            return result
    except (json.JSONDecodeError, ValueError):
        pass

    # strip markdown fences -- handle ```json\n{...}\n``` and variations
    stripped = text
    if "```" in stripped:
        # pull out everything between first ``` and last ```
        parts = stripped.split("```")
        for part in parts:
            chunk = part.strip()
            if chunk.startswith("json"):
                chunk = chunk[4:].strip()
            if chunk.startswith("{"):
                try:
                    result = _extract_codes(json.loads(chunk))
                    if result:
                        return result
                except (json.JSONDecodeError, ValueError):
                    pass

    # try to find any JSON object in the text
    brace_match = re.search(r'\{[^{}]*"drg_code"[^{}]*\}', text, re.DOTALL)
    if brace_match:
        try:
            result = _extract_codes(json.loads(brace_match.group(0)))
            if result:
                return result
        except (json.JSONDecodeError, ValueError):
            pass

    # broader match for nested brackets (array values)
    brace_match2 = re.search(r'\{.*?"drg_code".*?\}', text, re.DOTALL)
    if brace_match2:
        try:
            result = _extract_codes(json.loads(brace_match2.group(0)))
            if result:
                return result
        except (json.JSONDecodeError, ValueError):
            pass

    # last resort: find 3-digit numbers that look like DRG codes
    numbers = re.findall(r'\b(\d{2,3})\b', text)
    # filter to actual valid DRG codes from our top-K set
    import pandas as pd
    try:
        drg30 = pd.read_csv(config.DRG30_CSV)
        valid_codes = set(drg30["drg_code"].tolist()[:config.TOP_K_CODES])
    except Exception:
        valid_codes = None

    plausible = []
    for n in numbers:
        val = int(n)
        if valid_codes and val in valid_codes:
            plausible.append(val)
        elif valid_codes is None and 1 <= val <= 999:
            plausible.append(val)
    if plausible:
        # deduplicate while preserving order
        seen = set()
        deduped = []
        for c in plausible:
            if c not in seen:
                seen.add(c)
                deduped.append(c)
        return deduped[:config.TOP_K_PREDICT]

    return []


def _extract_retry_delay(err_str):
    """pull the recommended wait time out of a 429 error message"""
    m = re.search(r'[Rr]etry.*?(\d+\.?\d*)s', err_str)
    if m:
        return max(float(m.group(1)), 5.0)
    return 15.0  # conservative default for free tier


def predict_single(system_msg, user_msg, model=None, max_retries=8):
    """
    send one prediction request to gemini.
    returns (codes, raw_response_text):
      - codes: list of predicted DRG codes
      - raw_response_text: the literal string Gemini returned
    """
    if model is None:
        model = config.MODEL_PREDICT

    for attempt in range(max_retries):
        try:
            resp = client.models.generate_content(
                model=model,
                contents=[
                    types.Content(role="user", parts=[types.Part(text=user_msg)])
                ],
                config=types.GenerateContentConfig(
                    system_instruction=system_msg,
                    temperature=0.1,  # low temp for more deterministic coding
                    max_output_tokens=2048,  # thinking models use tokens for reasoning too
                ),
            )
            raw = resp.text
            codes = parse_drg_response(raw)
            if codes:
                return codes, raw

            print(f"  warning: couldn't parse response on attempt {attempt+1}: {raw[:80]}...")

        except Exception as e:
            err_str = str(e)
            if "429" in err_str:
                wait = _extract_retry_delay(err_str)
                print(f"  rate limited (attempt {attempt+1}), waiting {wait:.0f}s...")
                print(f"    full error: {err_str[:200]}")
                time.sleep(wait)
            else:
                print(f"  API error (attempt {attempt+1}): {type(e).__name__}: {str(e)[:80]}")
                if attempt < max_retries - 1:
                    time.sleep(2 ** (attempt + 1))

    return [], ""


def predict_batch(samples, retriever, guidelines, top_k=None):
    """
    run predictions on a list of test samples.
    each sample is {discharge_summary, drg_code (true label)}.
    returns list of {true_code, predicted_codes, discharge_summary}.
    """
    from pipeline.prompt_builder import build_full_prompt

    results = []
    total = len(samples)

    for i, sample in enumerate(samples):
        text = sample["discharge_summary"]
        true_code = sample["drg_code"]

        # RAG: retrieve similar training examples
        similar = retriever.retrieve(text, n=config.N_SHOTS)

        # build prompt
        sys_msg, usr_msg = build_full_prompt(guidelines, similar, text, top_k)

        # predict
        predicted, raw_response = predict_single(sys_msg, usr_msg)

        results.append({
            "true_code": true_code,
            "predicted_codes": predicted,
            "discharge_summary": text[:200] + "...",
            "n_similar_retrieved": len(similar),
            "system_prompt": sys_msg,
            "user_prompt": usr_msg,
            "raw_model_response": raw_response,
        })

        # progress
        top1_match = predicted[0] == true_code if predicted else False
        print(f"  [{i+1}/{total}] true={true_code}, pred={predicted}, match={top1_match}")

    return results
