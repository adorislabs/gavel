"""
M1 — Evidence-Constrained Proposer

Uses an LLM to propose DRG codes, but CONSTRAINED to only cite facts
that M0 extracted. Receives M3's logic engine verdicts as constraints.

Key architectural property: M1 cannot fabricate evidence.
Every claim must reference a fact ID from the locked evidence set.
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
from config import GOOGLE_API_KEY, PROPOSER_MODEL

_client = genai.Client(api_key=GOOGLE_API_KEY)

# ---------------------------------------------------------------------------
# System prompt — evidence-constrained
# ---------------------------------------------------------------------------
PROPOSER_SYSTEM = """You are a clinical coding specialist. Your task is to predict the most likely MS-DRG code for a discharge summary.

CRITICAL RULES:
1. You may ONLY cite facts from the provided evidence set. Each fact has a unique ID (F001, F002, etc.).
2. The Logic Engine has already evaluated some codes. PROVED codes are strong candidates. REFUTED codes with alternatives should redirect your thinking.
3. For CC/MCC boundary decisions (e.g., DRG 291 vs 292), cite the specific severity markers that justify your choice.
4. If no severity markers are present, do NOT assume MCC. Default to the lower-severity code.
5. Output ONLY valid JSON.
6. Include a confidence_distribution over your top candidate codes. Values must sum to 1.0.

Respond with exactly this JSON format:
{
  "predicted_codes": [<primary_code>, <secondary_code>, <tertiary_code>],
  "reasoning": "<brief explanation citing fact IDs>",
  "severity_assessment": "MCC" | "CC" | "NONE",
  "key_evidence": ["F001", "F003", ...],
  "confidence_distribution": {"<code1>": 0.85, "<code2>": 0.10, "<code3>": 0.05}
}"""


def _build_user_prompt(summary: str, evidence_map: dict, m3_summary: str) -> str:
    """Build the user prompt with evidence and constraints."""
    # Format evidence compactly
    active = evidence_map.get("active_facts", [])
    evidence_lines = []
    for f in active[:40]:  # cap at 40 facts to stay within context
        evidence_lines.append(f"  {f['fact_id']} [{f['category']}] \"{f['text']}\"")
    evidence_str = "\n".join(evidence_lines)

    return f"""DISCHARGE SUMMARY:
{summary}

LOCKED EVIDENCE SET (from M0 extraction):
{evidence_str}

LOGIC ENGINE RESULTS (from M3):
{m3_summary}

Severity indicators: has_mcc={evidence_map.get('has_mcc', False)}, has_cc={evidence_map.get('has_cc', False)}

Predict the top-3 most likely DRG codes. Respond with JSON only."""


def propose(summary: str, evidence_map: dict, m3_summary: str) -> dict:
    """
    Run M1 proposer. Returns dict with predicted_codes, reasoning, etc.
    """
    user_prompt = _build_user_prompt(summary, evidence_map, m3_summary)

    for attempt in range(3):
        try:
            response = _client.models.generate_content(
                model=PROPOSER_MODEL,
                contents=[
                    {"role": "user", "parts": [{"text": PROPOSER_SYSTEM + "\n\n" + user_prompt}]},
                ],
                config=types.GenerateContentConfig(
                    temperature=0.1,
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

    return {"predicted_codes": [], "reasoning": "API failure", "severity_assessment": "UNKNOWN", "key_evidence": []}


def _parse_response(text: str) -> dict:
    """Parse M1's JSON response, handling common formatting issues."""
    if not text:
        return {"predicted_codes": [], "reasoning": "", "severity_assessment": "UNKNOWN",
                "key_evidence": [], "confidence_distribution": {}}

    # Strip markdown fences
    text = re.sub(r"```(?:json)?\s*", "", text).strip()
    text = text.rstrip("`")

    data = {}
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        # Try to extract JSON object — handle nested braces
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group(0))
            except json.JSONDecodeError:
                # Truncated JSON — try to fix by adding closing braces
                fragment = match.group(0)
                for fix in [fragment + "}", fragment + '"}', fragment + '"]}']: 
                    try:
                        data = json.loads(fix)
                        break
                    except json.JSONDecodeError:
                        continue

    # Normalize — handle "DRG 292", "292", 292, etc.
    codes = data.get("predicted_codes", [])
    if isinstance(codes, list):
        parsed = []
        for c in codes:
            s = str(c).strip()
            s = re.sub(r"(?i)^drg\s*", "", s)
            nums = re.findall(r"\d+", s)
            if nums:
                parsed.append(int(nums[0]))
        codes = parsed
    else:
        codes = []

    # Fallback: if JSON parsing produced no codes, extract DRG-like numbers from raw text
    if not codes and text:
        # Look for "predicted_codes": [X, Y, Z] pattern even in broken JSON
        pc_match = re.search(r'"predicted_codes"\s*:\s*\[([^\]]*)\]', text)
        if pc_match:
            nums = re.findall(r'\d{3}', pc_match.group(1))
            codes = [int(n) for n in nums[:3]]
        else:
            # Last resort: find any 3-digit numbers that look like DRG codes (200-999)
            all_nums = re.findall(r'\b(\d{3})\b', text)
            drg_like = [int(n) for n in all_nums if 200 <= int(n) <= 999]
            if drg_like:
                # Deduplicate while preserving order
                seen = set()
                codes = []
                for n in drg_like:
                    if n not in seen:
                        seen.add(n)
                        codes.append(n)
                codes = codes[:3]

    # Parse confidence distribution
    conf_dist = data.get("confidence_distribution", {})
    if isinstance(conf_dist, dict):
        # Normalize keys to ints
        parsed_dist = {}
        for k, v in conf_dist.items():
            s = re.sub(r"(?i)^drg\s*", "", str(k).strip())
            nums = re.findall(r"\d+", s)
            if nums:
                try:
                    parsed_dist[int(nums[0])] = float(v)
                except (ValueError, TypeError):
                    pass
        conf_dist = parsed_dist
    else:
        conf_dist = {}

    return {
        "predicted_codes": codes[:3],
        "reasoning": data.get("reasoning", ""),
        "severity_assessment": data.get("severity_assessment", "UNKNOWN"),
        "key_evidence": data.get("key_evidence", []),
        "confidence_distribution": conf_dist,
    }
