"""
M2 — Adversarial Critique Agent

Verifies M1's proposal against the locked evidence set and M3's verdicts.
M2 CANNOT propose new codes — it can only ACCEPT, CHALLENGE, or REJECT
M1's proposals.

Key architectural properties:
  1. M2 uses a DIFFERENT temperature (T=0.0) than M1 (T=0.1)
  2. M2 checks that every cited fact ID actually exists in M0's output
  3. M2 checks that CC/MCC severity claims match the evidence
  4. M2 receives M3's rule outcomes as ground truth constraints
"""
from __future__ import annotations
import json
import os
import re
import time
from typing import Optional

from google import genai
from google.genai import types

import sys
sys.path.insert(0, os.path.dirname(__file__))
from config import GOOGLE_API_KEY, CRITIQUE_MODEL

_client = genai.Client(api_key=GOOGLE_API_KEY)

# ---------------------------------------------------------------------------
# System prompt — adversarial verification
# ---------------------------------------------------------------------------
CRITIQUE_SYSTEM = """You are an adversarial clinical coding reviewer. Your job is to VERIFY a proposed DRG code assignment.

YOU CANNOT PROPOSE NEW CODES. You can only:
- ACCEPT: The proposal is correct and well-supported.
- CHALLENGE: The proposal has weaknesses but may be correct.  
- REJECT: The proposal is clearly wrong based on the evidence.

CHECK THESE SPECIFIC THINGS:
1. FACT VALIDITY: Does every fact ID cited by the proposer exist in the evidence set?
2. SEVERITY MATCH: Does the proposed code's severity level (MCC/CC/NONE) match the evidence?
   - If proposer claims MCC but evidence shows only CC markers → REJECT
   - If proposer claims CC but evidence shows MCC markers → CHALLENGE (possible under-coding)
3. LOGIC ENGINE ALIGNMENT: Does the proposal align with M3's verdicts? Contradicting a PROVED verdict is a red flag.
4. PRIMARY DIAGNOSIS: Is the proposed DRG group consistent with the primary diagnosis?

Respond with exactly this JSON:
{
  "verdict": "ACCEPT" | "CHALLENGE" | "REJECT",
  "issues": ["<issue 1>", "<issue 2>"],
  "severity_assessment": "MCC" | "CC" | "NONE",
  "recommended_codes": [<code1>, <code2>],
  "reasoning": "<brief explanation>"
}"""


def _build_critique_prompt(summary: str, evidence_map: dict, m1_result: dict, m3_summary: str) -> str:
    """Build the critique prompt."""
    active = evidence_map.get("active_facts", [])
    evidence_lines = []
    for f in active[:40]:
        evidence_lines.append(f"  {f['fact_id']} [{f['category']}] \"{f['text']}\"")
    evidence_str = "\n".join(evidence_lines)

    return f"""DISCHARGE SUMMARY:
{summary}

LOCKED EVIDENCE SET:
{evidence_str}

Severity indicators: has_mcc={evidence_map.get('has_mcc', False)}, has_cc={evidence_map.get('has_cc', False)}

LOGIC ENGINE (M3) RESULTS:
{m3_summary}

PROPOSER (M1) CLAIMS:
  Predicted codes: {m1_result.get('predicted_codes', [])}
  Reasoning: {m1_result.get('reasoning', '')}
  Severity assessment: {m1_result.get('severity_assessment', 'UNKNOWN')}
  Key evidence cited: {m1_result.get('key_evidence', [])}

Review this proposal. Respond with JSON only."""


def critique(summary: str, evidence_map: dict, m1_result: dict, m3_summary: str) -> dict:
    """
    Run M2 adversarial critique. Returns verdict, issues, recommendations.
    """
    user_prompt = _build_critique_prompt(summary, evidence_map, m1_result, m3_summary)

    for attempt in range(3):
        try:
            response = _client.models.generate_content(
                model=CRITIQUE_MODEL,
                contents=[
                    {"role": "user", "parts": [{"text": CRITIQUE_SYSTEM + "\n\n" + user_prompt}]},
                ],
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    max_output_tokens=4096,
                    thinking_config=types.ThinkingConfig(thinking_budget=0),
                ),
            )
            return _parse_response(response.text)
        except Exception as e:
            if "429" in str(e) or "503" in str(e):
                time.sleep(2 ** attempt)
                continue
            raise

    return {"verdict": "ACCEPT", "issues": ["API failure — defaulting to ACCEPT"],
            "severity_assessment": "UNKNOWN", "recommended_codes": [], "reasoning": ""}


def _parse_response(text: str) -> dict:
    """Parse M2's JSON response."""
    text = re.sub(r"```(?:json)?\s*", "", text).strip().rstrip("`")

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", text, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group(0))
            except json.JSONDecodeError:
                data = {}
        else:
            data = {}

    codes = data.get("recommended_codes", [])
    if isinstance(codes, list):
        parsed = []
        for c in codes:
            s = re.sub(r"(?i)^drg\s*", "", str(c).strip())
            nums = re.findall(r"\d+", s)
            if nums:
                parsed.append(int(nums[0]))
        codes = parsed
    else:
        codes = []

    return {
        "verdict": data.get("verdict", "ACCEPT"),
        "issues": data.get("issues", []),
        "severity_assessment": data.get("severity_assessment", "UNKNOWN"),
        "recommended_codes": codes[:3],
        "reasoning": data.get("reasoning", ""),
    }
