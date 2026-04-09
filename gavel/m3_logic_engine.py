"""
M3 — Datalog-Style Logic Engine (Non-Generative, Data-Driven)

Loads DRG assignment rules from JSON config and applies them against
M0's evidence map. No hardcoded per-DRG Python functions.

Adding a new DRG = editing drg_rules.json, not writing Python code.

Outputs for each candidate DRG:
  PROVED       — evidence present AND severity matches
  REFUTED      — evidence present but severity doesn't match (returns nearest valid alternative)
  UNDETERMINED — evidence ambiguous
"""
from __future__ import annotations
import json
import os
import re
from dataclasses import dataclass, asdict, field
from typing import List, Dict, Optional, Tuple

from config import TARGET_CODES

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class Verdict:
    drg_code: int
    status: str           # PROVED | REFUTED | UNDETERMINED
    reason: str
    supporting_facts: List[str] = field(default_factory=list)  # fact IDs
    confidence: float = 0.0
    nearest_valid: Optional[int] = None   # suggested alternative when REFUTED
    group_name: Optional[str] = None

    def to_dict(self):
        return asdict(self)


# ---------------------------------------------------------------------------
# Rules loader
# ---------------------------------------------------------------------------

_RULES_PATH = os.path.join(os.path.dirname(__file__), "data", "drg_rules.json")

def load_rules(path: str = _RULES_PATH) -> dict:
    """Load DRG rules from the JSON configuration file."""
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Evidence matching
# ---------------------------------------------------------------------------

def _find_matching_facts(evidence_map: dict, search_terms: List[str]) -> Tuple[bool, List[str]]:
    """
    Check if any of the search terms appear in the evidence map's diagnoses or procedures.
    Returns (found, list_of_matching_fact_ids).
    """
    matching_ids = []

    # Search across all active facts (diagnoses + procedures)
    for fact in evidence_map.get("active_facts", []):
        fact_text = fact["text"].lower()
        for term in search_terms:
            term_lower = term.lower()
            # Use word boundary matching for short terms (<=4 chars), substring for longer
            if len(term_lower) <= 4:
                if re.search(r'\b' + re.escape(term_lower) + r'\b', fact_text):
                    matching_ids.append(fact["fact_id"])
                    break
            else:
                if term_lower in fact_text:
                    matching_ids.append(fact["fact_id"])
                    break

    return len(matching_ids) > 0, list(set(matching_ids))


def _determine_severity(evidence_map: dict) -> str:
    """Determine the overall severity level from the evidence map."""
    if evidence_map.get("has_mcc", False):
        return "MCC"
    elif evidence_map.get("has_cc", False):
        return "CC"
    return "NONE"


def _severity_matches(required: str, actual: str) -> bool:
    """Check if the actual severity matches the required severity for a DRG code."""
    if required == "ANY":
        return True
    if required == "MCC":
        return actual == "MCC"
    if required == "CC":
        return actual == "CC"
    if required == "NONE":
        return actual == "NONE"
    if required == "NONE_OR_CC":
        return actual in ("NONE", "CC")
    return False


def _find_nearest_valid(group_codes: dict, actual_severity: str) -> Optional[int]:
    """
    When a code is REFUTED because severity doesn't match, find the code
    in the same group that DOES match the actual severity.
    """
    for code_str, spec in group_codes.items():
        if _severity_matches(spec["severity"], actual_severity):
            return int(code_str)
    return None


# ---------------------------------------------------------------------------
# Core engine
# ---------------------------------------------------------------------------

def evaluate_rules(evidence_map: dict, rules: Optional[dict] = None) -> List[Verdict]:
    """
    Evaluate all DRG rules against the evidence map.
    Returns a list of Verdicts sorted by: PROVED first, then confidence descending.
    """
    if rules is None:
        rules = load_rules()

    actual_severity = _determine_severity(evidence_map)
    verdicts: List[Verdict] = []

    for group_name, group in rules.get("drg_groups", {}).items():
        required = group["required_evidence"]
        search_terms = required.get("diagnoses", [])

        has_evidence, fact_ids = _find_matching_facts(evidence_map, search_terms)

        if not has_evidence:
            # No evidence for this group at all → REFUTE all codes in it
            for code_str, spec in group["codes"].items():
                verdicts.append(Verdict(
                    drg_code=int(code_str),
                    status="REFUTED",
                    reason=f"No {group_name} diagnosis found in evidence",
                    supporting_facts=[],
                    confidence=0.0,
                    group_name=group_name,
                ))
            continue

        # Evidence found — now check severity for each code in the group
        for code_str, spec in group["codes"].items():
            code = int(code_str)
            required_sev = spec["severity"]

            if _severity_matches(required_sev, actual_severity):
                verdicts.append(Verdict(
                    drg_code=code,
                    status="PROVED",
                    reason=f"{group_name}: {spec['name']} — evidence present, severity={actual_severity} matches requirement={required_sev}",
                    supporting_facts=fact_ids,
                    confidence=0.90 if required_sev == actual_severity else 0.80,
                    group_name=group_name,
                ))
            else:
                nearest = _find_nearest_valid(group["codes"], actual_severity)
                verdicts.append(Verdict(
                    drg_code=code,
                    status="REFUTED",
                    reason=f"{group_name}: evidence present but severity={actual_severity} doesn't match required={required_sev}",
                    supporting_facts=fact_ids,
                    confidence=0.0,
                    nearest_valid=nearest,
                    group_name=group_name,
                ))

    # Sort: PROVED first, then by confidence descending
    priority = {"PROVED": 0, "UNDETERMINED": 1, "REFUTED": 2}
    verdicts.sort(key=lambda v: (priority.get(v.status, 3), -v.confidence))

    # Filter to TARGET_CODES only.
    # If a PROVED code is not in TARGET_CODES, find the closest target code in the same group.
    filtered = []
    for v in verdicts:
        if v.drg_code in TARGET_CODES:
            filtered.append(v)
        elif v.status == "PROVED":
            # This code proved but isn't in our target set.
            # Find the closest target code from the same group.
            group_codes = rules.get("drg_groups", {}).get(v.group_name, {}).get("codes", {})
            for code_str in group_codes:
                if int(code_str) in TARGET_CODES:
                    alt_spec = group_codes[code_str]
                    filtered.append(Verdict(
                        drg_code=int(code_str),
                        status="PROVED",
                        reason=f"{v.group_name}: remapped from {v.drg_code} (not in target set). {alt_spec['name']}",
                        supporting_facts=v.supporting_facts,
                        confidence=v.confidence * 0.9,  # slight penalty for remapping
                        group_name=v.group_name,
                    ))
                    break  # take the first target code in the group

    # Re-sort after filtering
    filtered.sort(key=lambda v: (priority.get(v.status, 3), -v.confidence))
    return filtered


def anchor_by_primary_dx(verdicts: List[Verdict], primary_dx_group: Optional[str]) -> List[Verdict]:
    """
    When M3 proves multiple DRGs across different groups, boost the confidence
    of the DRG whose group matches the primary-diagnosis anchor from M0.

    This is a soft tiebreaker — it doesn't disable any proved code, it just
    reranks so the admission-reason-aligned DRG sorts first.
    """
    if not primary_dx_group:
        return verdicts

    # Boost proved codes whose group matches the primary dx
    for v in verdicts:
        if v.status == "PROVED" and v.group_name == primary_dx_group:
            v.confidence = min(v.confidence + 0.08, 1.0)
            v.reason = v.reason + f" [PrimaryDx anchor: {primary_dx_group}]"

    # Re-sort
    priority = {"PROVED": 0, "UNDETERMINED": 1, "REFUTED": 2}
    verdicts.sort(key=lambda v: (priority.get(v.status, 3), -v.confidence))
    return verdicts


def get_proved_codes(verdicts: List[Verdict]) -> List[int]:
    """Return DRG codes with PROVED status, in confidence order (deduplicated)."""
    seen = set()
    result = []
    for v in verdicts:
        if v.status == "PROVED" and v.drg_code not in seen:
            seen.add(v.drg_code)
            result.append(v.drg_code)
    return result


def get_refuted_with_alternatives(verdicts: List[Verdict]) -> Dict[int, int]:
    """Return {refuted_code: nearest_valid_code} for codes with alternatives."""
    return {
        v.drg_code: v.nearest_valid
        for v in verdicts
        if v.status == "REFUTED" and v.nearest_valid is not None
    }


def check_mutual_exclusions(verdicts: List[Verdict], rules: Optional[dict] = None) -> List[str]:
    """
    Check for mutual exclusion violations among PROVED verdicts.
    Returns list of violation descriptions.
    """
    if rules is None:
        rules = load_rules()

    proved = set(get_proved_codes(verdicts))
    violations = []

    for group in rules.get("mutual_exclusion_groups", []):
        group_codes = set(group["codes"])
        overlap = proved & group_codes
        if len(overlap) > 1:
            violations.append(
                f"MUTUAL_EXCLUSION: {group['group']} — codes {overlap} conflict. {group['reason']}"
            )

    return violations


def format_verdicts_summary(verdicts: List[Verdict]) -> str:
    """Format verdicts into a concise summary for M1/M2 prompts."""
    proved = [v for v in verdicts if v.status == "PROVED"]
    refuted_with_alt = [v for v in verdicts if v.status == "REFUTED" and v.nearest_valid]

    lines = []
    if proved:
        lines.append("PROVED codes:")
        for v in proved:
            lines.append(f"  DRG {v.drg_code}: {v.reason} (facts: {', '.join(v.supporting_facts)})")

    if refuted_with_alt:
        lines.append("REFUTED codes with alternatives:")
        for v in refuted_with_alt:
            lines.append(f"  DRG {v.drg_code} → suggest DRG {v.nearest_valid}: {v.reason}")

    return "\n".join(lines) if lines else "No codes proved or refuted."


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Quick test with a mock evidence map
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    from m0_extractor import extract_facts, build_evidence_map

    sample = """CHIEF COMPLAINT: 75-year-old male with worsening shortness of breath.
    HISTORY: Known systolic heart failure with EF 25%. History of COPD, HTN, DM2.
    Presented with acute decompensated heart failure. No septic shock.
    Started on IV furosemide. BNP significantly elevated."""

    facts = extract_facts(sample)
    evidence = build_evidence_map(facts)
    verdicts = evaluate_rules(evidence)

    print(f"Severity: MCC={evidence['has_mcc']}, CC={evidence['has_cc']}")
    print(f"\nVerdicts:")
    for v in verdicts:
        if v.status != "REFUTED" or v.nearest_valid:
            alt = f" → suggest {v.nearest_valid}" if v.nearest_valid else ""
            print(f"  DRG {v.drg_code}: {v.status}{alt} — {v.reason}")

    proved = get_proved_codes(verdicts)
    print(f"\nPROVED: {proved}")
    print(f"\nSummary for LLMs:\n{format_verdicts_summary(verdicts)}")
