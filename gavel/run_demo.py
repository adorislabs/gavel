#!/usr/bin/env python3
"""
run_demo.py — GAVEL Demo Runner

Reads discharge summaries from input.txt, runs the FULL pipeline, and
saves every module's intermediate output to separate experiment folders.

Experiment 1 (exp_1_drg_output/): DRG code prediction
Experiment 2 (exp_2_icd9_output/): ICD-9-CM code prediction

Usage:
    python run_demo.py                  # run both experiments
    python run_demo.py --exp drg        # DRG only
    python run_demo.py --exp icd9       # ICD-9 only
    python run_demo.py --input path.txt # custom input file
    python run_demo.py --offline        # skip LLM calls (M0+M3 only)
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import time
from datetime import datetime

sys.path.insert(0, os.path.dirname(__file__))

from m0_extractor import extract_facts, build_evidence_map
from m3_logic_engine import (
    evaluate_rules, get_proved_codes, get_refuted_with_alternatives,
    format_verdicts_summary, anchor_by_primary_dx,
)
from m3_icd9_engine import (
    evaluate_icd9_rules, get_proved_icd9, anchor_by_primary_dx as icd9_anchor,
    format_icd9_verdicts_summary,
)
from m4_gate_v2 import resolve, should_reloop
from entropy_router import should_skip_m2, compute_entropy


# ---------------------------------------------------------------------------
# Input parser
# ---------------------------------------------------------------------------
def parse_input_file(path: str) -> list:
    """
    Parse input.txt into a list of cases.
    Cases are separated by ---CASE--- delimiters.
    Each case may have DRG_CODE: and ICD9_CODE: ground truth lines.
    """
    with open(path) as f:
        raw = f.read()

    blocks = [b.strip() for b in raw.split("---CASE---") if b.strip()]
    cases = []

    for block in blocks:
        lines = block.split("\n")
        drg_code = None
        icd9_code = None
        text_lines = []

        for line in lines:
            stripped = line.strip()
            if stripped.startswith("DRG_CODE:"):
                try:
                    drg_code = int(stripped.split(":", 1)[1].strip())
                except ValueError:
                    pass
            elif stripped.startswith("ICD9_CODE:"):
                icd9_code = stripped.split(":", 1)[1].strip()
            else:
                text_lines.append(line)

        cases.append({
            "discharge_summary": "\n".join(text_lines).strip(),
            "drg_code": drg_code,
            "icd9_code": icd9_code,
        })

    return cases


# ---------------------------------------------------------------------------
# Module runners (save intermediate outputs)
# ---------------------------------------------------------------------------
def run_m0(summary: str) -> dict:
    """Run M0 and return structured output."""
    t0 = time.time()
    facts = extract_facts(summary)
    evidence_map = build_evidence_map(facts, summary)
    evidence_map["_raw_summary"] = summary  # for ICD-9 site keyword matching
    elapsed = time.time() - t0

    return {
        "module": "M0_Evidence_Extractor",
        "elapsed_seconds": round(elapsed, 4),
        "n_facts_total": evidence_map.get("n_facts", 0),
        "n_facts_active": evidence_map.get("n_active", 0),
        "has_mcc": evidence_map.get("has_mcc", False),
        "has_cc": evidence_map.get("has_cc", False),
        "primary_dx_group": evidence_map.get("primary_dx_group"),
        "diagnoses": evidence_map.get("diagnosis_texts", []),
        "procedures": evidence_map.get("procedure_texts", []),
        "mcc_markers": [f["text"] for f in evidence_map.get("mcc_markers", [])],
        "cc_markers": [f["text"] for f in evidence_map.get("cc_markers", [])],
        "negated_facts": [f["text"] for f in evidence_map.get("negated_facts", [])],
        "fact_table": [
            {
                "fact_id": f.fact_id,
                "text": f.text,
                "category": f.category,
                "negated": f.negated,
            }
            for f in facts
        ],
        "_evidence_map": evidence_map,  # internal, not saved
    }


def run_m3_drg(evidence_map: dict) -> dict:
    """Run M3 DRG rule engine."""
    t0 = time.time()
    verdicts = evaluate_rules(evidence_map)
    verdicts = anchor_by_primary_dx(verdicts, evidence_map.get("primary_dx_group"))
    proved = get_proved_codes(verdicts)
    refuted_alts = get_refuted_with_alternatives(verdicts)
    summary = format_verdicts_summary(verdicts)
    elapsed = time.time() - t0

    return {
        "module": "M3_DRG_Rule_Engine",
        "elapsed_seconds": round(elapsed, 6),
        "proved_codes": proved,
        "refuted_with_alternatives": {str(k): v for k, v in refuted_alts.items()},
        "verdicts": [
            {
                "drg_code": v.drg_code,
                "status": v.status,
                "reason": v.reason,
                "confidence": v.confidence,
                "supporting_facts": v.supporting_facts,
                "nearest_valid": v.nearest_valid,
                "group_name": v.group_name,
            }
            for v in verdicts if v.status != "REFUTED" or v.nearest_valid
        ],
        "summary_for_llm": summary,
        "_verdicts": verdicts,
        "_proved": proved,
        "_refuted_alts": refuted_alts,
    }


def run_m3_icd9(evidence_map: dict) -> dict:
    """Run M3 ICD-9 rule engine."""
    t0 = time.time()
    verdicts = evaluate_icd9_rules(evidence_map)
    verdicts = icd9_anchor(verdicts, evidence_map.get("primary_dx_group"))
    proved = get_proved_icd9(verdicts)
    summary = format_icd9_verdicts_summary(verdicts)
    elapsed = time.time() - t0

    return {
        "module": "M3_ICD9_Rule_Engine",
        "elapsed_seconds": round(elapsed, 6),
        "proved_codes": proved,
        "verdicts": [
            {
                "icd9_code": v.icd9_code,
                "status": v.status,
                "reason": v.reason,
                "confidence": v.confidence,
                "supporting_facts": v.supporting_facts,
                "group_name": v.group_name,
            }
            for v in verdicts if v.status != "REFUTED"
        ],
        "summary_for_llm": summary,
        "_verdicts": verdicts,
        "_proved": proved,
    }


def run_m1(summary: str, evidence_map: dict, m3_summary: str, code_type: str = "DRG") -> dict:
    """Run M1 proposer."""
    from m1_proposer_v2 import propose as drg_propose, PROPOSER_SYSTEM
    from config import PROPOSER_MODEL

    t0 = time.time()
    if code_type == "ICD9":
        # Modify system prompt for ICD-9
        result = _propose_icd9(summary, evidence_map, m3_summary)
    else:
        result = drg_propose(summary, evidence_map, m3_summary)
    elapsed = time.time() - t0

    return {
        "module": f"M1_Proposer ({code_type})",
        "model": PROPOSER_MODEL,
        "temperature": 0.1,
        "elapsed_seconds": round(elapsed, 2),
        "predicted_codes": result.get("predicted_codes", []),
        "reasoning": result.get("reasoning", ""),
        "severity_assessment": result.get("severity_assessment", ""),
        "key_evidence": result.get("key_evidence", []),
        "confidence_distribution": result.get("confidence_distribution", {}),
        "_result": result,
    }


def _propose_icd9(summary: str, evidence_map: dict, m3_summary: str) -> dict:
    """Run M1 with ICD-9-specific prompt."""
    from google import genai
    from google.genai import types
    from config import GOOGLE_API_KEY, PROPOSER_MODEL
    import re

    client = genai.Client(api_key=GOOGLE_API_KEY)

    system = """You are a clinical coding specialist. Your task is to predict the most likely PRIMARY ICD-9-CM diagnosis code for a discharge summary.

CRITICAL RULES:
1. You may ONLY cite facts from the provided evidence set (F001, F002, etc.).
2. The Logic Engine has already evaluated some codes. PROVED codes are strong candidates.
3. Pick the MOST SPECIFIC code that is supported by the evidence.
4. ICD-9-CM codes have decimal points (e.g., 428.21, 995.92, 682.6).
5. Output ONLY valid JSON.

Respond with exactly this JSON format:
{
  "predicted_codes": ["<primary_code>", "<secondary>", "<tertiary>"],
  "reasoning": "<brief explanation citing fact IDs>",
  "severity_assessment": "MCC" | "CC" | "NONE",
  "key_evidence": ["F001", "F003"],
  "confidence_distribution": {"<code1>": 0.85, "<code2>": 0.10, "<code3>": 0.05}
}"""

    active = evidence_map.get("active_facts", [])
    evidence_lines = [f"  {f['fact_id']} [{f['category']}] \"{f['text']}\"" for f in active[:40]]

    user_prompt = f"""DISCHARGE SUMMARY:
{summary}

LOCKED EVIDENCE SET (from M0 extraction):
{chr(10).join(evidence_lines)}

LOGIC ENGINE (M3 ICD-9) RESULTS:
{m3_summary}

Severity indicators: has_mcc={evidence_map.get('has_mcc', False)}, has_cc={evidence_map.get('has_cc', False)}

Predict the top-3 most likely ICD-9-CM primary diagnosis codes. Respond with JSON only."""

    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model=PROPOSER_MODEL,
                contents=[{"role": "user", "parts": [{"text": system + "\n\n" + user_prompt}]}],
                config=types.GenerateContentConfig(
                    temperature=0.1,
                    max_output_tokens=4096,
                    thinking_config=types.ThinkingConfig(thinking_budget=0),
                ),
            )
            text = response.text or ""
            text = re.sub(r"```(?:json)?\s*", "", text).strip().rstrip("`")
            try:
                data = json.loads(text)
            except json.JSONDecodeError:
                match = re.search(r"\{.*\}", text, re.DOTALL)
                data = json.loads(match.group(0)) if match else {}
            # Normalize codes to strings
            codes = data.get("predicted_codes", [])
            data["predicted_codes"] = [str(c).strip() for c in codes]
            return data
        except Exception as e:
            if "429" in str(e) or "503" in str(e):
                import time as _time
                _time.sleep(2 ** attempt)
                continue
            raise

    return {"predicted_codes": [], "reasoning": "API failure", "severity_assessment": "UNKNOWN", "key_evidence": []}


def run_m2(summary: str, evidence_map: dict, m1_result: dict, m3_summary: str,
           code_type: str = "DRG") -> dict:
    """Run M2 adversarial critique."""
    from m2_critique_v2 import critique as drg_critique
    from config import CRITIQUE_MODEL

    t0 = time.time()
    if code_type == "ICD9":
        result = _critique_icd9(summary, evidence_map, m1_result, m3_summary)
    else:
        result = drg_critique(summary, evidence_map, m1_result, m3_summary)
    elapsed = time.time() - t0

    return {
        "module": f"M2_Critique ({code_type})",
        "model": CRITIQUE_MODEL,
        "temperature": 0.0,
        "elapsed_seconds": round(elapsed, 2),
        "verdict": result.get("verdict", ""),
        "issues": result.get("issues", []),
        "severity_assessment": result.get("severity_assessment", ""),
        "recommended_codes": result.get("recommended_codes", []),
        "reasoning": result.get("reasoning", ""),
        "_result": result,
    }


def _critique_icd9(summary: str, evidence_map: dict, m1_result: dict, m3_summary: str) -> dict:
    """Run M2 with ICD-9-specific prompt."""
    from google import genai
    from google.genai import types
    from config import GOOGLE_API_KEY, CRITIQUE_MODEL
    import re

    client = genai.Client(api_key=GOOGLE_API_KEY)

    system = """You are an adversarial clinical coding reviewer. Verify the proposed ICD-9-CM code assignment.

YOU CANNOT PROPOSE NEW CODES. You can only ACCEPT, CHALLENGE, or REJECT.

CHECK:
1. FACT VALIDITY: Do cited fact IDs exist in the evidence?
2. CODE SPECIFICITY: Is the most specific applicable code chosen?
3. LOGIC ENGINE ALIGNMENT: Does the proposal match M3's ICD-9 verdicts?
4. PRIMARY DIAGNOSIS: Is this the correct primary dx for the admission?

Respond with exactly this JSON:
{
  "verdict": "ACCEPT" | "CHALLENGE" | "REJECT",
  "issues": ["<issue 1>"],
  "severity_assessment": "MCC" | "CC" | "NONE",
  "recommended_codes": ["<code>"],
  "reasoning": "<brief explanation>"
}"""

    active = evidence_map.get("active_facts", [])
    evidence_lines = [f"  {f['fact_id']} [{f['category']}] \"{f['text']}\"" for f in active[:40]]

    user_prompt = f"""DISCHARGE SUMMARY:
{summary}

LOCKED EVIDENCE SET:
{chr(10).join(evidence_lines)}

LOGIC ENGINE (M3 ICD-9) RESULTS:
{m3_summary}

PROPOSER (M1) ICD-9 CLAIMS:
  Predicted codes: {m1_result.get('predicted_codes', [])}
  Reasoning: {m1_result.get('reasoning', '')}
  Severity: {m1_result.get('severity_assessment', 'UNKNOWN')}
  Key evidence: {m1_result.get('key_evidence', [])}

Review this proposal. Respond with JSON only."""

    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model=CRITIQUE_MODEL,
                contents=[{"role": "user", "parts": [{"text": system + "\n\n" + user_prompt}]}],
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    max_output_tokens=4096,
                    thinking_config=types.ThinkingConfig(thinking_budget=0),
                ),
            )
            text = response.text or ""
            text = re.sub(r"```(?:json)?\s*", "", text).strip().rstrip("`")
            try:
                data = json.loads(text)
            except json.JSONDecodeError:
                match = re.search(r"\{.*\}", text, re.DOTALL)
                data = json.loads(match.group(0)) if match else {}
            codes = data.get("recommended_codes", [])
            data["recommended_codes"] = [str(c).strip() for c in codes]
            return data
        except Exception as e:
            if "429" in str(e) or "503" in str(e):
                import time as _time
                _time.sleep(2 ** attempt)
                continue
            raise

    return {"verdict": "ACCEPT", "issues": ["API failure"], "severity_assessment": "UNKNOWN",
            "recommended_codes": [], "reasoning": ""}


def run_m4_drg(m1_out: dict, m2_out: dict, m3_out: dict, evidence_map: dict) -> dict:
    """Run M4 DRG resolver."""
    t0 = time.time()
    resolution = resolve(
        m1_out["_result"], m2_out["_result"],
        m3_out["_proved"], m3_out["_refuted_alts"],
        evidence_map, 0,
    )
    elapsed = time.time() - t0

    return {
        "module": "M4_Vote_Resolver (DRG)",
        "elapsed_seconds": round(elapsed, 6),
        "final_codes": resolution.final_codes,
        "resolution_type": resolution.resolution_type,
        "confidence": resolution.confidence,
        "vote_details": resolution.vote_details,
        "audit_trail": resolution.audit_trail,
        "disagreement": resolution.disagreement,
    }


def run_m4_icd9(m1_out: dict, m2_out: dict, m3_out: dict) -> dict:
    """Run a simplified M4 for ICD-9 (weighted voting adapted for string codes)."""
    t0 = time.time()

    votes = {}
    # M3 proved codes get +3
    for code in m3_out.get("_proved", []):
        votes[code] = votes.get(code, 0) + 3

    # M1 proposals: +3, +2, +1
    m1_codes = m1_out.get("_result", {}).get("predicted_codes", [])
    for i, code in enumerate(m1_codes[:3]):
        code_str = str(code)
        weight = [3, 2, 1][i]
        votes[code_str] = votes.get(code_str, 0) + weight

    # M2 recommendations: +2
    m2_codes = m2_out.get("_result", {}).get("recommended_codes", [])
    for code in m2_codes:
        code_str = str(code)
        votes[code_str] = votes.get(code_str, 0) + 2

    # M2 reject penalty
    if m2_out.get("_result", {}).get("verdict") == "REJECT" and m1_codes:
        top_code = str(m1_codes[0])
        votes[top_code] = votes.get(top_code, 0) - 3

    # Sort by votes
    sorted_codes = sorted(votes.items(), key=lambda x: -x[1])
    final_codes = [c for c, v in sorted_codes if v > 0][:3]

    # Determine resolution type
    if not final_codes:
        res_type, conf = "NO_PREDICTION", 0.0
    elif len(set([m1_codes[0] if m1_codes else None] +
                 m2_codes[:1] +
                 m3_out.get("_proved", [])[:1])) == 1 and final_codes:
        res_type, conf = "UNANIMOUS", 0.98
    elif final_codes[0] in m3_out.get("_proved", []):
        res_type, conf = "M3_PROVED", 0.92
    else:
        res_type, conf = "MAJORITY", 0.82

    elapsed = time.time() - t0

    return {
        "module": "M4_Vote_Resolver (ICD-9)",
        "elapsed_seconds": round(elapsed, 6),
        "final_codes": final_codes,
        "resolution_type": res_type,
        "confidence": conf,
        "vote_details": dict(sorted_codes),
        "audit_trail": " | ".join(f"{c}: {v} votes" for c, v in sorted_codes[:5]),
    }


def run_entropy(m1_out: dict, m3_proved: list) -> dict:
    """Run entropy routing decision."""
    m1_result = m1_out.get("_result", {})
    conf_dist = m1_result.get("confidence_distribution", {})
    entropy = compute_entropy(conf_dist)

    m1_codes = m1_result.get("predicted_codes", [])
    m1_top = str(m1_codes[0]) if m1_codes else None
    m3_proved_str = [str(c) for c in m3_proved]
    agreement = m1_top in m3_proved_str if m1_top else False

    threshold = 0.5
    skip = entropy <= threshold and agreement

    return {
        "module": "Entropy_Router (H5)",
        "entropy": round(entropy, 4) if entropy != float("inf") else "inf",
        "threshold": threshold,
        "m1_top_code": m1_top,
        "m1_m3_agreement": agreement,
        "skip_m2": skip,
        "decision": "SKIP M2 (confident + agreement)" if skip else "ROUTE TO M2 (uncertain or disagreement)",
        "confidence_distribution": {str(k): round(v, 4) for k, v in conf_dist.items()},
    }


# ---------------------------------------------------------------------------
# Save helpers
# ---------------------------------------------------------------------------
def _save(data: dict, path: str):
    """Save dict to JSON, stripping internal keys."""
    clean = {k: v for k, v in data.items() if not k.startswith("_")}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(clean, f, indent=2, default=str)


# ---------------------------------------------------------------------------
# Experiment runners
# ---------------------------------------------------------------------------
def run_drg_experiment(cases: list, output_dir: str, offline: bool = False):
    """Run DRG prediction experiment."""
    print(f"\n{'='*60}")
    print(f"  EXPERIMENT 1: DRG Code Prediction")
    print(f"  Output: {output_dir}")
    print(f"  Cases: {len(cases)}")
    print(f"  Mode: {'OFFLINE (M0+M3 only)' if offline else 'FULL pipeline'}")
    print(f"{'='*60}")

    results = []

    for i, case in enumerate(cases):
        case_dir = os.path.join(output_dir, f"case_{i+1}")
        summary = case["discharge_summary"]
        true_code = case.get("drg_code")

        print(f"\n--- Case {i+1} (true DRG: {true_code}) ---")

        # M0
        m0 = run_m0(summary)
        evidence_map = m0.pop("_evidence_map")
        _save(m0, os.path.join(case_dir, "m0_extracted_facts.json"))
        print(f"  M0: {m0['n_facts_active']} active facts, MCC={m0['has_mcc']}, CC={m0['has_cc']}")

        # M3 DRG
        m3 = run_m3_drg(evidence_map)
        _save(m3, os.path.join(case_dir, "m3_drg_verdicts.json"))
        print(f"  M3: PROVED {m3['proved_codes']}")

        if offline:
            predicted = m3["proved_codes"][:3]
            correct = predicted[0] == true_code if predicted and true_code else None
            final = {
                "mode": "OFFLINE (M0+M3 only)",
                "predicted_codes": predicted,
                "true_code": true_code,
                "correct_top1": correct,
            }
            _save(final, os.path.join(case_dir, "final_result.json"))
            results.append(final)
            print(f"  Result: predicted={predicted[:1]}, correct={correct}")
            continue

        # M1
        m1 = run_m1(summary, evidence_map, m3["summary_for_llm"], "DRG")
        _save(m1, os.path.join(case_dir, "m1_proposals.json"))
        print(f"  M1: proposed {m1['predicted_codes']}")

        # Entropy routing
        entropy_out = run_entropy(m1, m3["_proved"])
        _save(entropy_out, os.path.join(case_dir, "entropy_routing.json"))
        print(f"  H5: entropy={entropy_out['entropy']}, skip_m2={entropy_out['skip_m2']}")

        # M2
        m2 = run_m2(summary, evidence_map, m1["_result"], m3["summary_for_llm"], "DRG")
        _save(m2, os.path.join(case_dir, "m2_critiques.json"))
        print(f"  M2: {m2['verdict']}")

        # M4
        m4 = run_m4_drg(m1, m2, m3, evidence_map)
        _save(m4, os.path.join(case_dir, "m4_resolution.json"))
        print(f"  M4: {m4['final_codes']} [{m4['resolution_type']}] conf={m4['confidence']}")

        # Final result
        predicted = m4["final_codes"]
        correct = predicted[0] == true_code if predicted and true_code else None
        final = {
            "mode": "FULL",
            "true_code": true_code,
            "predicted_codes": predicted,
            "correct_top1": correct,
            "resolution_type": m4["resolution_type"],
            "confidence": m4["confidence"],
            "audit_trail": m4["audit_trail"],
        }
        _save(final, os.path.join(case_dir, "final_result.json"))
        results.append(final)
        mark = "✓" if correct else "✗" if correct is not None else "?"
        print(f"  {mark} predicted={predicted[:1]}, true={true_code}")

    # Summary
    _save_summary(results, output_dir, "DRG")
    return results


def run_icd9_experiment(cases: list, output_dir: str, offline: bool = False):
    """Run ICD-9 prediction experiment."""
    print(f"\n{'='*60}")
    print(f"  EXPERIMENT 2: ICD-9-CM Code Prediction")
    print(f"  Output: {output_dir}")
    print(f"  Cases: {len(cases)}")
    print(f"  Mode: {'OFFLINE (M0+M3 only)' if offline else 'FULL pipeline'}")
    print(f"{'='*60}")

    results = []

    for i, case in enumerate(cases):
        case_dir = os.path.join(output_dir, f"case_{i+1}")
        summary = case["discharge_summary"]
        true_code = case.get("icd9_code")

        print(f"\n--- Case {i+1} (true ICD-9: {true_code}) ---")

        # M0 (same extractor for both experiments)
        m0 = run_m0(summary)
        evidence_map = m0.pop("_evidence_map")
        _save(m0, os.path.join(case_dir, "m0_extracted_facts.json"))
        print(f"  M0: {m0['n_facts_active']} active facts")

        # M3 ICD-9
        m3 = run_m3_icd9(evidence_map)
        _save(m3, os.path.join(case_dir, "m3_icd9_verdicts.json"))
        print(f"  M3: PROVED {m3['proved_codes']}")

        if offline:
            predicted = m3["proved_codes"][:3]
            correct = predicted[0] == true_code if predicted and true_code else None
            final = {
                "mode": "OFFLINE (M0+M3 only)",
                "predicted_codes": predicted,
                "true_code": true_code,
                "correct_top1": correct,
            }
            _save(final, os.path.join(case_dir, "final_result.json"))
            results.append(final)
            print(f"  Result: predicted={predicted[:1]}, correct={correct}")
            continue

        # M1 ICD-9
        m1 = run_m1(summary, evidence_map, m3["summary_for_llm"], "ICD9")
        _save(m1, os.path.join(case_dir, "m1_proposals.json"))
        print(f"  M1: proposed {m1['predicted_codes']}")

        # M2 ICD-9
        m2 = run_m2(summary, evidence_map, m1["_result"], m3["summary_for_llm"], "ICD9")
        _save(m2, os.path.join(case_dir, "m2_critiques.json"))
        print(f"  M2: {m2['verdict']}")

        # M4 ICD-9
        m4 = run_m4_icd9(m1, m2, m3)
        _save(m4, os.path.join(case_dir, "m4_resolution.json"))
        print(f"  M4: {m4['final_codes']} [{m4['resolution_type']}] conf={m4['confidence']}")

        # Final result
        predicted = m4["final_codes"]
        correct = predicted[0] == true_code if predicted and true_code else None
        final = {
            "mode": "FULL",
            "true_code": true_code,
            "predicted_codes": predicted,
            "correct_top1": correct,
            "resolution_type": m4["resolution_type"],
            "confidence": m4["confidence"],
            "audit_trail": m4["audit_trail"],
        }
        _save(final, os.path.join(case_dir, "final_result.json"))
        results.append(final)
        mark = "✓" if correct else "✗" if correct is not None else "?"
        print(f"  {mark} predicted={predicted[:1]}, true={true_code}")

    _save_summary(results, output_dir, "ICD-9")
    return results


def _save_summary(results: list, output_dir: str, label: str):
    """Save experiment summary."""
    n = len(results)
    correct = sum(1 for r in results if r.get("correct_top1"))
    acc = correct / n if n else 0

    summary = {
        "experiment": label,
        "timestamp": datetime.now().isoformat(),
        "n_cases": n,
        "n_correct": correct,
        "accuracy": round(acc, 4),
        "per_case": [
            {
                "case": i + 1,
                "true": r.get("true_code"),
                "predicted": r.get("predicted_codes", [])[:1],
                "correct": r.get("correct_top1"),
                "resolution": r.get("resolution_type", "N/A"),
                "confidence": r.get("confidence", 0),
            }
            for i, r in enumerate(results)
        ],
    }

    path = os.path.join(output_dir, "experiment_summary.json")
    with open(path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n  {label} Summary: {correct}/{n} correct ({acc:.1%})")
    print(f"  Saved to {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="GAVEL Demo Runner")
    parser.add_argument("--input", default=os.path.join(os.path.dirname(__file__), "data", "input.txt"),
                        help="Path to input.txt with discharge summaries")
    parser.add_argument("--exp", choices=["drg", "icd9", "both"], default="both",
                        help="Which experiment to run")
    parser.add_argument("--offline", action="store_true",
                        help="Skip LLM calls, run M0+M3 only")
    parser.add_argument("--output-base", default=os.path.dirname(__file__),
                        help="Base directory for experiment output folders")
    args = parser.parse_args()

    cases = parse_input_file(args.input)
    print(f"Loaded {len(cases)} cases from {args.input}")

    if args.exp in ("drg", "both"):
        drg_dir = os.path.join(args.output_base, "exp_1_drg_output")
        run_drg_experiment(cases, drg_dir, offline=args.offline)

    if args.exp in ("icd9", "both"):
        icd9_dir = os.path.join(args.output_base, "exp_2_icd9_output")
        run_icd9_experiment(cases, icd9_dir, offline=args.offline)

    print(f"\n{'='*60}")
    print("  Done. Check experiment folders for full intermediate outputs.")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
