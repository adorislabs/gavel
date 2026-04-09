#!/usr/bin/env python3
"""
llm_baseline.py — Vanilla LLM DRG predictor (no GAVEL pipeline)

Used in the Feng et al. dataset comparison (Experiment 3).
Takes a raw discharge summary, queries the LLM once with the full note
and a list of all 10 target DRG codes, returns predicted DRG code.

No M0 (no evidence locking), no M3 (no logic rules), no M2 (no critique).
This is the ablation baseline: pure LLM vs GAVEL.
"""
from __future__ import annotations
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))

from config import GOOGLE_API_KEY, PROPOSER_MODEL, DRG_GUIDELINES, TARGET_CODES


# ── DRG descriptions loaded once ─────────────────────────────────────────────
def _load_drg_descriptions() -> dict[int, str]:
    """Load plain-language DRG descriptions from drg_guidelines.json."""
    try:
        with open(DRG_GUIDELINES) as f:
            raw = json.load(f)
        # Format: {"291": "Heart failure...", ...}  or list of dicts
        if isinstance(raw, dict):
            return {int(k): v for k, v in raw.items() if k.isdigit()}
        if isinstance(raw, list):
            out = {}
            for entry in raw:
                if isinstance(entry, dict):
                    code = entry.get("drg_code") or entry.get("code")
                    desc = entry.get("description") or entry.get("desc", "")
                    if code:
                        out[int(code)] = desc
            return out
    except Exception:
        pass
    return {}


_DRG_DESCRIPTIONS: dict[int, str] = {}


def _get_descriptions() -> dict[int, str]:
    global _DRG_DESCRIPTIONS
    if not _DRG_DESCRIPTIONS:
        _DRG_DESCRIPTIONS = _load_drg_descriptions()
    return _DRG_DESCRIPTIONS


def _build_code_list() -> str:
    """Build the DRG code reference list for the prompt."""
    descs = _get_descriptions()
    lines = []
    for code in sorted(TARGET_CODES):
        desc = descs.get(code, "(no description available)")
        # Truncate to 120 chars to keep prompt manageable
        if len(desc) > 120:
            desc = desc[:117] + "..."
        lines.append(f"  DRG {code:>3}: {desc}")
    return "\n".join(lines)


# ── Baseline predictor ────────────────────────────────────────────────────────
SYSTEM_PROMPT = """\
You are a hospital billing specialist. Your job is to assign the most appropriate
MS-DRG (Medicare Severity Diagnosis Related Group) code to a discharge summary.

You will be given:
1. A discharge summary
2. A list of DRG codes you are allowed to predict (do NOT predict codes outside this list)

Rules:
- Predict ONLY from the allowed code list.
- If no code fits well, predict the closest one anyway.
- Do NOT make up codes.
- Keep reasoning under 20 words.
- Output valid JSON only, no markdown fencing.

Respond with exactly this JSON:
{"predicted_code": <integer>, "top3": [<int>, <int>, <int>], "reasoning": "<max 20 words>", "confidence": <0.0-1.0>}"""


def predict(discharge_summary: str) -> dict:
    """
    Run vanilla LLM DRG prediction (no GAVEL pipeline).

    Returns:
        {
            "predicted_code": int or None,
            "top3": list[int],
            "reasoning": str,
            "confidence": float,
            "elapsed_seconds": float,
            "model": str,
            "raw_response": str,
            "error": str or None,
        }
    """
    from google import genai
    from google.genai import types

    t0 = time.time()
    code_list = _build_code_list()

    user_prompt = f"""DISCHARGE SUMMARY:
{discharge_summary.strip()}

ALLOWED DRG CODES (predict ONLY from this list):
{code_list}

Respond with JSON only."""

    try:
        client = genai.Client(api_key=GOOGLE_API_KEY)
        resp = client.models.generate_content(
            model=PROPOSER_MODEL,
            contents=[{"role": "user", "parts": [{"text": SYSTEM_PROMPT + "\n\n" + user_prompt}]}],
            config=types.GenerateContentConfig(
                temperature=0.0,
                max_output_tokens=4096,
                thinking_config=types.ThinkingConfig(thinking_budget=0),
            ),
        )
        raw = resp.text.strip()
    except Exception as exc:
        return {
            "predicted_code": None,
            "top3": [],
            "reasoning": "",
            "confidence": 0.0,
            "elapsed_seconds": round(time.time() - t0, 2),
            "model": PROPOSER_MODEL,
            "raw_response": "",
            "error": str(exc),
        }

    elapsed = round(time.time() - t0, 2)

    # Strip markdown fences if model adds them
    clean = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.DOTALL).strip()

    try:
        parsed = json.loads(clean)
    except json.JSONDecodeError:
        return {
            "predicted_code": None,
            "top3": [],
            "reasoning": raw[:200],
            "confidence": 0.0,
            "elapsed_seconds": elapsed,
            "model": PROPOSER_MODEL,
            "raw_response": raw,
            "error": "JSON parse error",
        }

    # Validate predicted_code is in target set
    predicted = parsed.get("predicted_code")
    top3_raw = parsed.get("top3", [])

    def _safe_int(v) -> int | None:
        try:
            return int(v)
        except (TypeError, ValueError):
            return None

    predicted = _safe_int(predicted)
    top3 = [x for x in (_safe_int(v) for v in top3_raw) if x is not None]

    # If predicted not in target, pick highest-confidence in-scope code from top3
    if predicted not in TARGET_CODES:
        in_scope = [c for c in top3 if c in TARGET_CODES]
        predicted = in_scope[0] if in_scope else predicted

    return {
        "predicted_code": predicted,
        "top3": top3,
        "reasoning": parsed.get("reasoning", ""),
        "confidence": float(parsed.get("confidence", 0.5)),
        "elapsed_seconds": elapsed,
        "model": PROPOSER_MODEL,
        "raw_response": raw,
        "error": None,
    }


if __name__ == "__main__":
    # Quick smoke test
    test_summary = (
        "78-year-old male admitted with septic shock secondary to pneumonia. "
        "Intubated on arrival, transferred to ICU. Cultures positive for Streptococcus "
        "pneumoniae. Treated with broad-spectrum antibiotics and vasopressors. "
        "Discharged after 14-day stay, stable."
    )
    print("Running vanilla LLM baseline on test summary...")
    result = predict(test_summary)
    print(json.dumps(result, indent=2))
