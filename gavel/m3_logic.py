"""
M3 — Logic Engine (Datalog-style CC/MCC Rule Compiler)
------------------------------------------------------
Encodes ICD-10 / MS-DRG classification rules as deterministic logic.
Given M0's evidence map, produces verdicts: PROVED / REFUTED / UNDETERMINED
for each candidate DRG code.

This is the non-generative "rule firewall" that catches upcoding attempts
and enforces mutual exclusion (e.g., DRG 291 vs 292).
"""
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple


@dataclass
class Verdict:
    drg_code: int
    status: str  # PROVED, REFUTED, UNDETERMINED
    reason: str
    supporting_facts: List[str] = field(default_factory=list)
    confidence: float = 0.0


# ---------------------------------------------------------------------------
# DRG Rule Definitions — the 10 codes in scope
# ---------------------------------------------------------------------------
# Each rule is a function: evidence_map -> (status, reason, supporting_fact_ids)

def _has_unnegated(evidence_map: dict, label: str, patterns: list) -> Tuple[bool, List[str]]:
    """Check if evidence_map has any unnegated fact matching one of patterns."""
    matching = []
    for f in evidence_map["all_facts"]:
        if f["negated"]:
            continue
        if f["label"] == label or (not label):
            text_lower = f["text"].lower()
            for p in patterns:
                if p.lower() in text_lower:
                    matching.append(f["fact_id"])
                    break
    return len(matching) > 0, matching


def rule_291(ev: dict) -> Verdict:
    """DRG 291: Heart Failure & Shock WITH MCC"""
    has_hf, hf_ids = _has_unnegated(ev, "DIAGNOSIS", [
        "heart failure", "cardiomyopathy", "hfref", "hfpef",
        "myocarditis", "cardiogenic shock"
    ])
    has_mcc = ev.get("has_mcc", False)
    mcc_ids = [f["fact_id"] for f in ev["severity_markers"]["mcc"] if not f["negated"]]

    if has_hf and has_mcc:
        return Verdict(291, "PROVED",
                       "Heart failure/shock present WITH MCC evidence",
                       hf_ids + mcc_ids, 0.9)
    elif has_hf and not has_mcc:
        return Verdict(291, "REFUTED",
                       "Heart failure present but NO MCC evidence — consider 292 or 293",
                       hf_ids, 0.8)
    else:
        return Verdict(291, "REFUTED",
                       "No heart failure/shock diagnosis found", [], 0.7)


def rule_292(ev: dict) -> Verdict:
    """DRG 292: Heart Failure & Shock WITH CC (not MCC)"""
    has_hf, hf_ids = _has_unnegated(ev, "DIAGNOSIS", [
        "heart failure", "cardiomyopathy", "hfref", "hfpef",
        "myocarditis"
    ])
    has_mcc = ev.get("has_mcc", False)
    has_cc = ev.get("has_cc", False)
    cc_ids = [f["fact_id"] for f in ev["severity_markers"]["cc"] if not f["negated"]]

    if has_hf and has_cc and not has_mcc:
        return Verdict(292, "PROVED",
                       "Heart failure present WITH CC but WITHOUT MCC",
                       hf_ids + cc_ids, 0.9)
    elif has_hf and has_mcc:
        return Verdict(292, "REFUTED",
                       "Heart failure present but has MCC — should be 291",
                       hf_ids, 0.85)
    elif has_hf and not has_cc:
        return Verdict(292, "REFUTED",
                       "Heart failure present but no CC — consider 293",
                       hf_ids, 0.7)
    else:
        return Verdict(292, "REFUTED",
                       "No heart failure diagnosis found", [], 0.7)


def rule_871(ev: dict) -> Verdict:
    """DRG 871: Septicemia/Severe Sepsis WITHOUT MV >96h WITH MCC"""
    has_sepsis, sep_ids = _has_unnegated(ev, "", [
        "sepsis", "septic shock", "septicemia", "bacteremia"
    ])
    has_mcc = ev.get("has_mcc", False)
    mcc_ids = [f["fact_id"] for f in ev["severity_markers"]["mcc"] if not f["negated"]]

    if has_sepsis and has_mcc:
        return Verdict(871, "PROVED",
                       "Sepsis/septicemia WITH MCC evidence",
                       sep_ids + mcc_ids, 0.9)
    elif has_sepsis:
        return Verdict(871, "UNDETERMINED",
                       "Sepsis present but MCC evidence unclear — may be 872",
                       sep_ids, 0.5)
    else:
        return Verdict(871, "REFUTED",
                       "No sepsis/septicemia diagnosis found", [], 0.7)


def rule_885(ev: dict) -> Verdict:
    """DRG 885: Psychoses"""
    has_psych, ids = _has_unnegated(ev, "DIAGNOSIS", [
        "psychosis", "psychoses", "psychotic",
        "schizophren", "schizoaffective",
        "bipolar", "manic", "mania",
        "hallucination", "delusion", "disorganized"
    ])
    if has_psych:
        return Verdict(885, "PROVED",
                       "Psychotic disorder diagnosis found",
                       ids, 0.85)
    return Verdict(885, "REFUTED",
                   "No psychosis-related diagnosis found", [], 0.7)


def rule_470(ev: dict) -> Verdict:
    """DRG 470: Major Joint Replacement WITHOUT MCC"""
    has_joint, j_ids = _has_unnegated(ev, "", [
        "arthroplasty", "joint replacement", "knee replacement",
        "hip replacement"
    ])
    has_mcc = ev.get("has_mcc", False)

    if has_joint and not has_mcc:
        return Verdict(470, "PROVED",
                       "Major joint replacement WITHOUT MCC",
                       j_ids, 0.9)
    elif has_joint and has_mcc:
        return Verdict(470, "REFUTED",
                       "Major joint replacement but HAS MCC — consider 469",
                       j_ids, 0.8)
    return Verdict(470, "REFUTED",
                   "No joint replacement procedure found", [], 0.7)


def rule_603(ev: dict) -> Verdict:
    """DRG 603: Cellulitis WITHOUT MCC"""
    has_cell, ids = _has_unnegated(ev, "DIAGNOSIS", ["cellulitis"])
    has_mcc = ev.get("has_mcc", False)

    if has_cell and not has_mcc:
        return Verdict(603, "PROVED",
                       "Cellulitis diagnosis WITHOUT MCC",
                       ids, 0.85)
    elif has_cell and has_mcc:
        return Verdict(603, "REFUTED",
                       "Cellulitis but HAS MCC — consider 602",
                       ids, 0.8)
    return Verdict(603, "REFUTED",
                   "No cellulitis diagnosis found", [], 0.7)


def rule_690(ev: dict) -> Verdict:
    """DRG 690: Kidney/Urinary Tract Infections WITHOUT MCC"""
    has_uti, ids = _has_unnegated(ev, "DIAGNOSIS", [
        "pyelonephritis", "cystitis", "urinary tract infection", "UTI"
    ])
    has_mcc = ev.get("has_mcc", False)

    if has_uti and not has_mcc:
        return Verdict(690, "PROVED",
                       "Kidney/UTI diagnosis WITHOUT MCC",
                       ids, 0.85)
    elif has_uti and has_mcc:
        return Verdict(690, "REFUTED",
                       "Kidney/UTI but HAS MCC — consider 689",
                       ids, 0.8)
    return Verdict(690, "REFUTED",
                   "No kidney/urinary tract infection found", [], 0.7)


def rule_683(ev: dict) -> Verdict:
    """DRG 683: Renal Failure WITH CC"""
    has_renal, ids = _has_unnegated(ev, "DIAGNOSIS", [
        "renal failure", "renal disease", "renal insufficiency",
        "ESRD", "end-stage renal",
        "hyperkalemia", "uremic",
        "acute kidney injury", "AKI",
        "nephritis", "nephropathy",
        "chronic kidney disease", "CKD",
        "hemodialysis"
    ])
    has_cc = ev.get("has_cc", False)
    has_mcc = ev.get("has_mcc", False)

    if has_renal and has_cc and not has_mcc:
        return Verdict(683, "PROVED",
                       "Renal failure WITH CC but not MCC",
                       ids, 0.85)
    elif has_renal and has_mcc:
        # 682 is not in our code set; 683 is closest match
        return Verdict(683, "PROVED",
                       "Renal failure with MCC (682 not in code set, 683 closest)",
                       ids, 0.70)
    elif has_renal:
        return Verdict(683, "UNDETERMINED",
                       "Renal failure found; CC/MCC status ambiguous",
                       ids, 0.5)
    return Verdict(683, "REFUTED",
                   "No renal failure diagnosis found", [], 0.7)


def rule_378(ev: dict) -> Verdict:
    """DRG 378: GI Hemorrhage WITH CC"""
    has_gi, ids = _has_unnegated(ev, "DIAGNOSIS", [
        "gastrointestinal bleed", "gastrointestinal hemorrhage",
        "GI bleed", "GI hemorrhage", "melena", "hematemesis",
        "erosive esophagitis"
    ])
    has_cc = ev.get("has_cc", False)
    has_mcc = ev.get("has_mcc", False)

    if has_gi and has_cc and not has_mcc:
        return Verdict(378, "PROVED",
                       "GI hemorrhage WITH CC but not MCC",
                       ids, 0.85)
    elif has_gi and has_mcc:
        return Verdict(378, "REFUTED",
                       "GI hemorrhage but HAS MCC — consider 377",
                       ids, 0.8)
    elif has_gi:
        return Verdict(378, "UNDETERMINED",
                       "GI hemorrhage found; CC/MCC status unclear",
                       ids, 0.5)
    return Verdict(378, "REFUTED",
                   "No GI hemorrhage diagnosis found", [], 0.7)


def rule_392(ev: dict) -> Verdict:
    """DRG 392: Esophagitis/Gastroenteritis/Digestive Disorders WITHOUT MCC"""
    has_gi, ids = _has_unnegated(ev, "DIAGNOSIS", [
        "esophagitis", "gastroenteritis", "gastritis", "GERD",
        "digestive disorder", "gastropathy", "peptic ulcer",
        "dyspepsia", "functional dyspepsia", "duodenitis"
    ])
    has_mcc = ev.get("has_mcc", False)

    if has_gi and not has_mcc:
        return Verdict(392, "PROVED",
                       "Digestive disorder WITHOUT MCC",
                       ids, 0.8)
    elif has_gi and has_mcc:
        return Verdict(392, "REFUTED",
                       "Digestive disorder WITH MCC — consider 391",
                       ids, 0.8)
    return Verdict(392, "REFUTED",
                   "No esophagitis/gastroenteritis/digestive disorder found", [], 0.7)


# ---------------------------------------------------------------------------
# Rule registry
# ---------------------------------------------------------------------------
RULE_REGISTRY = {
    291: rule_291,
    292: rule_292,
    871: rule_871,
    885: rule_885,
    470: rule_470,
    603: rule_603,
    690: rule_690,
    683: rule_683,
    378: rule_378,
    392: rule_392,
}

TARGET_CODES = list(RULE_REGISTRY.keys())


def evaluate_all_rules(evidence_map: dict) -> List[Verdict]:
    """Run all DRG rules against the evidence map. Returns sorted verdicts."""
    verdicts = []
    for code, rule_fn in RULE_REGISTRY.items():
        v = rule_fn(evidence_map)
        verdicts.append(v)

    # Sort: PROVED first, then UNDETERMINED, then REFUTED; by confidence desc
    priority = {"PROVED": 0, "UNDETERMINED": 1, "REFUTED": 2}
    verdicts.sort(key=lambda v: (priority.get(v.status, 3), -v.confidence))
    return verdicts


def get_proved_codes(verdicts: List[Verdict]) -> List[int]:
    """Return DRG codes with PROVED status."""
    return [v.drg_code for v in verdicts if v.status == "PROVED"]


def get_candidate_codes(verdicts: List[Verdict]) -> List[int]:
    """Return DRG codes that are PROVED or UNDETERMINED (not refuted)."""
    return [v.drg_code for v in verdicts if v.status != "REFUTED"]


def check_mutual_exclusion(verdicts: List[Verdict]) -> List[str]:
    """
    Check for mutual exclusion violations.
    E.g. 291 and 292 cannot both be PROVED.
    """
    proved = set(get_proved_codes(verdicts))
    violations = []

    # 291 vs 292 vs 293 — only one heart failure DRG
    hf_codes = proved & {291, 292, 293}
    if len(hf_codes) > 1:
        violations.append(
            f"MUTUAL_EXCLUSION: DRG codes {hf_codes} — only one HF code can apply"
        )

    # 871 vs 872 — sepsis with/without MCC
    sep_codes = proved & {871, 872}
    if len(sep_codes) > 1:
        violations.append(
            f"MUTUAL_EXCLUSION: DRG codes {sep_codes} — only one sepsis code can apply"
        )

    # 377 vs 378 vs 379 — GI hemorrhage severity
    gi_codes = proved & {377, 378, 379}
    if len(gi_codes) > 1:
        violations.append(
            f"MUTUAL_EXCLUSION: DRG codes {gi_codes} — only one GI hemorrhage code"
        )

    # 682 vs 683 vs 684 — renal failure severity
    renal_codes = proved & {682, 683, 684}
    if len(renal_codes) > 1:
        violations.append(
            f"MUTUAL_EXCLUSION: DRG codes {renal_codes} — only one renal failure code"
        )

    return violations


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Test with a mock evidence map
    from m0_ner import extract_facts, facts_to_evidence_map

    sample = """CHIEF COMPLAINT: 75-year-old male with worsening shortness of breath.
    Patient has dilated cardiomyopathy (EF 15%), DM2, HTN, CKD Stage 4.
    Developed severe sepsis with septic shock requiring norepinephrine.
    Acute kidney injury requiring temporary hemodialysis.
    Atrial fibrillation with rapid ventricular response."""

    facts = extract_facts(sample)
    ev = facts_to_evidence_map(facts)
    verdicts = evaluate_all_rules(ev)

    print("Logic Engine Verdicts:")
    for v in verdicts:
        print(f"  DRG {v.drg_code}: {v.status} (conf={v.confidence:.2f})")
        print(f"    Reason: {v.reason}")
        if v.supporting_facts:
            print(f"    Facts: {v.supporting_facts}")

    violations = check_mutual_exclusion(verdicts)
    if violations:
        print("\nViolations:")
        for v in violations:
            print(f"  {v}")
