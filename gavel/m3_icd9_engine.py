"""
M3 — ICD-9-CM Logic Engine (Non-Generative, Data-Driven)

Adapted from m3_logic_engine.py for ICD-9 code prediction.
Loads ICD-9 assignment rules from icd9_rules.json and applies them
against M0's evidence map.

Key difference from DRG engine:
  - DRG: diagnosis group + severity → DRG code
  - ICD-9: specific diagnosis keywords + site/subtype → ICD-9 code
  - ICD-9 uses specificity ranking (SPECIFIC > SUBTYPE > DEFAULT > FALLBACK)
"""
from __future__ import annotations
import json
import os
import re
from dataclasses import dataclass, asdict, field
from typing import List, Dict, Optional, Tuple


@dataclass
class ICD9Verdict:
    icd9_code: str
    status: str           # PROVED | REFUTED | UNDETERMINED
    reason: str
    supporting_facts: List[str] = field(default_factory=list)
    confidence: float = 0.0
    group_name: Optional[str] = None

    def to_dict(self):
        return asdict(self)


_RULES_PATH = os.path.join(os.path.dirname(__file__), "data", "icd9_rules.json")

def load_icd9_rules(path: str = _RULES_PATH) -> dict:
    with open(path) as f:
        return json.load(f)


def _find_matching_facts(evidence_map: dict, search_terms: List[str]) -> Tuple[bool, List[str]]:
    """Check if any search terms appear in active facts or the raw summary."""
    matching_ids = []
    for fact in evidence_map.get("active_facts", []):
        fact_text = fact["text"].lower()
        for term in search_terms:
            term_lower = term.lower()
            if len(term_lower) <= 4:
                if re.search(r'\b' + re.escape(term_lower) + r'\b', fact_text):
                    matching_ids.append(fact["fact_id"])
                    break
            else:
                if term_lower in fact_text:
                    matching_ids.append(fact["fact_id"])
                    break
    # Also check raw summary for ICD-9-specific phrases M0 may not extract
    raw = evidence_map.get("_raw_summary", "").lower()
    if raw and not matching_ids:
        for term in search_terms:
            if term.lower() in raw:
                matching_ids.append("RAW_MATCH")
                break
    return len(matching_ids) > 0, list(set(matching_ids))


def _check_site_keywords(evidence_map: dict, site_keywords: List[str]) -> bool:
    """Check if any site keywords appear in active facts, diagnosis texts, or raw summary."""
    for fact in evidence_map.get("active_facts", []):
        fact_text = fact["text"].lower()
        for kw in site_keywords:
            if kw.lower() in fact_text:
                return True
    # Also check diagnosis texts
    for dx in evidence_map.get("diagnosis_texts", []):
        for kw in site_keywords:
            if kw.lower() in dx.lower():
                return True
    # Also scan the full summary context (M0 stores it if available)
    raw = evidence_map.get("_raw_summary", "")
    if raw:
        raw_lower = raw.lower()
        for kw in site_keywords:
            if kw.lower() in raw_lower:
                return True
    return False


def _check_exclude_keywords(evidence_map: dict, exclude_keywords: List[str]) -> bool:
    """Check if any exclude keywords appear — if so, this code should NOT be assigned."""
    for fact in evidence_map.get("active_facts", []):
        fact_text = fact["text"].lower()
        for kw in exclude_keywords:
            if kw.lower() in fact_text:
                return True
    return False


_SPECIFICITY_RANK = {"SPECIFIC": 0, "SUBTYPE": 1, "DEFAULT": 2, "FALLBACK": 3}


def evaluate_icd9_rules(evidence_map: dict, rules: Optional[dict] = None) -> List[ICD9Verdict]:
    """
    Evaluate ICD-9 rules against the evidence map.
    Returns verdicts sorted by: PROVED first, then specificity, then confidence.
    """
    if rules is None:
        rules = load_icd9_rules()

    verdicts: List[ICD9Verdict] = []

    for group_name, group in rules.get("icd9_groups", {}).items():
        group_kws = group.get("group_keywords", [])
        has_group_evidence, group_facts = _find_matching_facts(evidence_map, group_kws)

        if not has_group_evidence:
            for code_str, spec in group["codes"].items():
                verdicts.append(ICD9Verdict(
                    icd9_code=code_str,
                    status="REFUTED",
                    reason=f"No {group_name} diagnosis found in evidence",
                    confidence=0.0,
                    group_name=group_name,
                ))
            continue

        # Group evidence found — evaluate each code by specificity
        for code_str, spec in group["codes"].items():
            required_kws = spec.get("required_keywords", [])
            exclude_kws = spec.get("exclude_keywords", [])
            site_kws = spec.get("site_keywords", [])
            specificity = spec.get("specificity", "DEFAULT")

            has_required, fact_ids = _find_matching_facts(evidence_map, required_kws)
            has_excluded = _check_exclude_keywords(evidence_map, exclude_kws) if exclude_kws else False
            site_ok = _check_site_keywords(evidence_map, site_kws) if site_kws else True

            if has_required and not has_excluded and site_ok:
                conf = {
                    "SPECIFIC": 0.95,
                    "SUBTYPE": 0.88,
                    "DEFAULT": 0.80,
                    "FALLBACK": 0.70,
                }.get(specificity, 0.75)

                verdicts.append(ICD9Verdict(
                    icd9_code=code_str,
                    status="PROVED",
                    reason=f"{group_name}: {spec['name']} — keywords matched, specificity={specificity}",
                    supporting_facts=fact_ids or group_facts,
                    confidence=conf,
                    group_name=group_name,
                ))
            elif has_required and has_excluded:
                verdicts.append(ICD9Verdict(
                    icd9_code=code_str,
                    status="REFUTED",
                    reason=f"{group_name}: keywords matched but exclusion keywords also present — more specific code exists",
                    supporting_facts=fact_ids,
                    confidence=0.0,
                    group_name=group_name,
                ))
            elif has_required and not site_ok:
                verdicts.append(ICD9Verdict(
                    icd9_code=code_str,
                    status="REFUTED",
                    reason=f"{group_name}: diagnosis found but body site doesn't match",
                    supporting_facts=fact_ids,
                    confidence=0.0,
                    group_name=group_name,
                ))
            else:
                verdicts.append(ICD9Verdict(
                    icd9_code=code_str,
                    status="UNDETERMINED",
                    reason=f"{group_name}: group evidence present but specific keywords for {code_str} not found",
                    supporting_facts=group_facts,
                    confidence=0.30,
                    group_name=group_name,
                ))

    # Sort: PROVED first, then by specificity rank, then confidence
    priority = {"PROVED": 0, "UNDETERMINED": 1, "REFUTED": 2}
    verdicts.sort(key=lambda v: (
        priority.get(v.status, 3),
        _SPECIFICITY_RANK.get(
            rules.get("icd9_groups", {}).get(v.group_name, {}).get("codes", {}).get(v.icd9_code, {}).get("specificity", "DEFAULT"),
            2
        ),
        -v.confidence,
    ))

    return verdicts


def get_proved_icd9(verdicts: List[ICD9Verdict]) -> List[str]:
    """Return proved ICD-9 codes in confidence order."""
    seen = set()
    result = []
    for v in verdicts:
        if v.status == "PROVED" and v.icd9_code not in seen:
            seen.add(v.icd9_code)
            result.append(v.icd9_code)
    return result


def anchor_by_primary_dx(verdicts: List[ICD9Verdict], primary_dx_group: Optional[str]) -> List[ICD9Verdict]:
    """Boost proved codes whose group matches the primary diagnosis."""
    if not primary_dx_group:
        return verdicts
    # Map primary_dx_group names to icd9 group names
    dx_to_icd9 = {
        "heart_failure": "heart_failure",
        "sepsis": "sepsis",
        "skin_infection": "cellulitis",
        "cellulitis": "cellulitis",
        "urinary_infection": "pyelonephritis_uti",
        "renal_failure": "renal_failure",
        "gi_hemorrhage": "gi_hemorrhage",
        "digestive": "digestive_disorders",
        "psychiatric": "psychoses",
    }
    target_group = dx_to_icd9.get(primary_dx_group, primary_dx_group)
    for v in verdicts:
        if v.status == "PROVED" and v.group_name == target_group:
            v.confidence = min(v.confidence + 0.08, 1.0)
            v.reason += f" [PrimaryDx anchor: {primary_dx_group}]"
    priority = {"PROVED": 0, "UNDETERMINED": 1, "REFUTED": 2}
    verdicts.sort(key=lambda v: (priority.get(v.status, 3), -v.confidence))
    return verdicts


def format_icd9_verdicts_summary(verdicts: List[ICD9Verdict]) -> str:
    """Format verdicts for M1/M2 prompts."""
    proved = [v for v in verdicts if v.status == "PROVED"]
    lines = []
    if proved:
        lines.append("PROVED ICD-9 codes:")
        for v in proved:
            lines.append(f"  {v.icd9_code}: {v.reason} (facts: {', '.join(v.supporting_facts)})")
    return "\n".join(lines) if lines else "No ICD-9 codes proved."


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    from m0_extractor import extract_facts, build_evidence_map

    sample = """CHIEF COMPLAINT: 75-year-old male with worsening shortness of breath.
    HISTORY: Known systolic heart failure with EF 25%. History of COPD, HTN, DM2.
    Presented with acute decompensated heart failure. No septic shock.
    Started on IV furosemide. BNP significantly elevated."""

    facts = extract_facts(sample)
    evidence = build_evidence_map(facts, sample)
    verdicts = evaluate_icd9_rules(evidence)
    verdicts = anchor_by_primary_dx(verdicts, evidence.get("primary_dx_group"))

    print(f"Severity: MCC={evidence['has_mcc']}, CC={evidence['has_cc']}")
    print(f"Primary Dx Group: {evidence.get('primary_dx_group')}")
    print(f"\nProved ICD-9 codes: {get_proved_icd9(verdicts)}")
    for v in verdicts:
        if v.status == "PROVED":
            print(f"  {v.icd9_code}: {v.reason}")
