"""
M1 — Proposer Agent (Evidence-Constrained DRG Prediction)
---------------------------------------------------------
Generates DRG code proposals, constrained to only cite facts from M0's
evidence map. Uses Gemini (or GPT if API key available).

Key difference from RP1 baseline: M1 must ground every claim in a
specific fact ID from the evidence map, enabling M2 to verify.
"""
import os
import sys
import json
import re
import time

sys.path.insert(0, os.path.dirname(__file__))
import config

from google import genai
from google.genai import types

client = genai.Client(api_key=config.GOOGLE_API_KEY)


PROPOSER_SYSTEM = """You are M1, the Proposer agent in the GAVEL clinical coding pipeline.

Your job: Given a discharge summary and its extracted evidence map, propose the top {top_k} most likely DRG codes.

CRITICAL RULES:
1. You MUST cite specific fact IDs (e.g., F001, F003) from the evidence map for every claim
2. You MUST explain the CC/MCC distinction when relevant (e.g., why 291 vs 292)
3. You MUST consider severity markers in the evidence map
4. You CANNOT invent diagnoses not found in the evidence map
5. Return your answer as JSON

The DRG codes in scope are: {codes}

Return format:
{{
  "proposals": [
    {{
      "drg_code": <int>,
      "confidence": <float 0-1>,
      "primary_diagnosis": "<text>",
      "supporting_facts": ["F001", "F003", ...],
      "reasoning": "<1-2 sentence justification citing fact IDs>"
    }}
  ]
}}"""


PROPOSER_USER = """## Discharge Summary
{summary}

## Evidence Map (from M0 NER Extractor)
{evidence_json}

## Logic Engine Hints (from M3)
{logic_hints}

Based on the evidence map and logic engine hints, propose the top {top_k} DRG codes.
Remember: cite specific fact IDs for every claim."""


def _format_logic_hints(verdicts) -> str:
    """Format M3 verdicts as readable hints for M1."""
    lines = []
    for v in verdicts:
        if v.status != "REFUTED":
            facts_str = ", ".join(v.supporting_facts) if v.supporting_facts else "none"
            lines.append(
                f"- DRG {v.drg_code}: {v.status} (conf={v.confidence:.2f}) — {v.reason} [facts: {facts_str}]"
            )
    if not lines:
        lines.append("- No strong candidates from logic engine; use evidence map to determine.")
    return "\n".join(lines)


def _parse_proposals(text: str) -> list:
    """Extract structured proposals from LLM response."""
    text = text.strip()

    # Try direct JSON parse
    try:
        obj = json.loads(text)
        if "proposals" in obj:
            return obj["proposals"]
    except (json.JSONDecodeError, ValueError):
        pass

    # Strip markdown fences
    if "```" in text:
        parts = text.split("```")
        for part in parts:
            chunk = part.strip()
            if chunk.startswith("json"):
                chunk = chunk[4:].strip()
            if chunk.startswith("{"):
                try:
                    obj = json.loads(chunk)
                    if "proposals" in obj:
                        return obj["proposals"]
                except (json.JSONDecodeError, ValueError):
                    pass

    # Regex fallback for JSON object
    match = re.search(r'\{.*?"proposals".*?\}', text, re.DOTALL)
    if match:
        try:
            obj = json.loads(match.group(0))
            if "proposals" in obj:
                return obj["proposals"]
        except (json.JSONDecodeError, ValueError):
            pass

    # Last resort: find drg_code numbers
    codes = re.findall(r'"drg_code"\s*:\s*(\d+)', text)
    if codes:
        return [{"drg_code": int(c), "confidence": 0.5, "reasoning": "parsed from partial response"} for c in codes]

    return []


def propose(summary: str, evidence_map: dict, verdicts: list,
            top_k: int = None) -> dict:
    """
    Call M1 to propose DRG codes grounded in evidence.

    Returns:
        {
          "proposals": [...],
          "raw_response": str,
          "predicted_codes": [int, ...]
        }
    """
    if top_k is None:
        top_k = config.TOP_K_PREDICT

    from m3_logic import TARGET_CODES

    sys_msg = PROPOSER_SYSTEM.format(
        top_k=top_k,
        codes=TARGET_CODES,
    )
    usr_msg = PROPOSER_USER.format(
        summary=summary,
        evidence_json=json.dumps(evidence_map, indent=2, default=str),
        logic_hints=_format_logic_hints(verdicts),
        top_k=top_k,
    )

    # API call with retry
    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model=config.PROPOSER_MODEL,
                contents=[
                    types.Content(role="user", parts=[
                        types.Part(text=f"[SYSTEM]\n{sys_msg}\n\n[USER]\n{usr_msg}")
                    ])
                ],
                config=types.GenerateContentConfig(
                    temperature=0.1,
                    max_output_tokens=1024,
                ),
            )
            raw = response.text
            break
        except Exception as e:
            err = str(e)
            if "429" in err or "quota" in err.lower():
                wait = 15.0 * (attempt + 1)
                print(f"  M1 rate limited, waiting {wait}s...")
                time.sleep(wait)
            else:
                print(f"  M1 error: {e}")
                raw = ""
                break
    else:
        raw = ""

    proposals = _parse_proposals(raw)

    # Extract predicted codes in order
    predicted_codes = []
    for p in proposals:
        code = p.get("drg_code")
        if code and code not in predicted_codes:
            predicted_codes.append(int(code))

    return {
        "proposals": proposals,
        "raw_response": raw,
        "predicted_codes": predicted_codes[:top_k],
    }
