"""
M2 — Critique Agent (Adversarial Verification)
-----------------------------------------------
Cross-references M1's proposals against M0's evidence map and M3's
logic verdicts. Identifies unsupported claims, severity mismatches,
and mutual exclusion violations.

Uses a different model/temperature than M1 to ensure adversarial diversity.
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


CRITIQUE_SYSTEM = """You are M2, the Critique agent in the GAVEL clinical coding pipeline.
Your role is ADVERSARIAL — you must rigorously challenge M1's DRG proposals.

Given:
- The original discharge summary
- M0's evidence map (extracted clinical facts)
- M3's logic engine verdicts
- M1's proposals with cited fact IDs

Your job:
1. VERIFY each cited fact ID actually exists in the evidence map
2. CHECK if the severity level (CC vs MCC) matches the proposed DRG
3. IDENTIFY any mutual exclusion violations (e.g., both 291 and 292 proposed)
4. FLAG unsupported claims — diagnoses cited without evidence
5. SUGGEST corrections if proposals are wrong

Be strict. If M1's reasoning has gaps, call them out.

Return format:
{{
  "critiques": [
    {{
      "drg_code": <int that was proposed>,
      "verdict": "ACCEPT" | "CHALLENGE" | "REJECT",
      "issues": ["<specific issue>", ...],
      "corrected_code": <int or null if no correction needed>,
      "explanation": "<why>"
    }}
  ],
  "recommended_codes": [<int>, ...],
  "severity_assessment": "MCC" | "CC" | "NONE",
  "key_findings": "<1-2 sentence summary>"
}}"""


CRITIQUE_USER = """## Discharge Summary
{summary}

## M0 Evidence Map
{evidence_json}

## M3 Logic Verdicts
{logic_hints}

## M1 Proposals
{proposals_json}

Critically evaluate each proposal. Are the fact citations valid? Is the CC/MCC distinction correct?"""


def _format_logic_hints(verdicts) -> str:
    lines = []
    for v in verdicts:
        facts_str = ", ".join(v.supporting_facts) if v.supporting_facts else "none"
        lines.append(
            f"- DRG {v.drg_code}: {v.status} (conf={v.confidence:.2f}) — {v.reason} [facts: {facts_str}]"
        )
    return "\n".join(lines)


def _parse_critique(text: str) -> dict:
    """Extract structured critique from LLM response."""
    text = text.strip()

    # Try direct JSON
    try:
        return json.loads(text)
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
                    return json.loads(chunk)
                except (json.JSONDecodeError, ValueError):
                    pass

    # Regex fallback
    match = re.search(r'\{.*?"critiques".*\}', text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except (json.JSONDecodeError, ValueError):
            pass

    # Minimal fallback
    return {
        "critiques": [],
        "recommended_codes": [],
        "severity_assessment": "UNKNOWN",
        "key_findings": "Failed to parse critique response",
    }


def critique(summary: str, evidence_map: dict, verdicts: list,
             m1_result: dict) -> dict:
    """
    Call M2 to adversarially verify M1's proposals.

    Returns parsed critique with recommended_codes.
    """
    sys_msg = CRITIQUE_SYSTEM
    usr_msg = CRITIQUE_USER.format(
        summary=summary,
        evidence_json=json.dumps(evidence_map, indent=2, default=str),
        logic_hints=_format_logic_hints(verdicts),
        proposals_json=json.dumps(m1_result["proposals"], indent=2, default=str),
    )

    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model=config.CRITIQUE_MODEL,
                contents=[
                    types.Content(role="user", parts=[
                        types.Part(text=f"[SYSTEM]\n{sys_msg}\n\n[USER]\n{usr_msg}")
                    ])
                ],
                config=types.GenerateContentConfig(
                    temperature=0.0,  # deterministic critique
                    max_output_tokens=1024,
                ),
            )
            raw = response.text
            break
        except Exception as e:
            err = str(e)
            if "429" in err or "quota" in err.lower():
                wait = 15.0 * (attempt + 1)
                print(f"  M2 rate limited, waiting {wait}s...")
                time.sleep(wait)
            else:
                print(f"  M2 error: {e}")
                raw = ""
                break
    else:
        raw = ""

    result = _parse_critique(raw)
    result["raw_response"] = raw

    # Extract recommended codes
    if "recommended_codes" not in result or not result["recommended_codes"]:
        # Fall through to M1's codes if M2 doesn't override
        result["recommended_codes"] = m1_result.get("predicted_codes", [])

    return result
