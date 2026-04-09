"""
M0 — NER Fact Extractor (Evidence Locking)
-------------------------------------------
Extracts clinical entities from discharge summaries using pattern-based
NER. This is the non-generative "evidence locking" layer that prevents
the sawtooth KEU drift pattern described in the GAVEL proposal.

Each extracted fact gets a unique ID and character offsets so that
downstream modules (M1, M2) can only cite locked evidence.
"""
import re
from dataclasses import dataclass, field, asdict
from typing import List, Optional


@dataclass
class ClinicalFact:
    """A single extracted clinical entity with provenance."""
    fact_id: str
    text: str
    label: str  # DIAGNOSIS, PROCEDURE, LAB, MEDICATION, ORGAN_SYSTEM, SEVERITY_MARKER
    start: int
    end: int
    negated: bool = False
    metadata: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Pattern banks — curated for the 10 DRG codes in scope
# ---------------------------------------------------------------------------

# Severity markers that distinguish CC from MCC
MCC_MARKERS = [
    r"septic shock", r"sepsis", r"severe sepsis",
    r"respiratory failure", r"acute respiratory distress",
    r"\bARDS\b", r"\bECMO\b", r"mechanical ventilation",
    r"cardiogenic shock", r"hemorrhagic shock",
    r"multi[- ]?organ failure", r"organ dysfunction",
    r"\bDIC\b", r"disseminated intravascular coagulation",
    r"acute kidney injury", r"\bAKI\b", r"hemodialysis",
    r"intubat(?:ed|ion)", r"vasopressor[s]?",
    r"norepinephrine", r"vasopressin",
    r"cardiac arrest", r"code blue",
    r"\bICU\b", r"intensive care",
]

CC_MARKERS = [
    r"\bCOPD\b", r"chronic obstructive pulmonary",
    r"hypertension", r"\bHTN\b",
    r"diabetes(?:\s+mellitus)?", r"\bDM\s*2?\b", r"type\s*2\s*diabetes",
    r"\bCKD\b", r"chronic kidney disease",
    r"atrial fibrillation", r"\bAFib\b",
    r"anemia", r"blood loss anemia",
    r"obesity", r"BMI\s*>\s*30", r"BMI\s+3[0-9]",
    r"mild cognitive impairment",
    r"dyslipidemia", r"hyperlipidemia",
    r"alcohol use disorder",
    r"\bGERD\b", r"gastroesophageal reflux",
    r"hypothyroidism",
    r"\bBPH\b", r"benign prostatic hyperplasia",
]

DIAGNOSIS_PATTERNS = [
    # Heart failure variants (DRG 291 vs 292)
    (r"(?:acute\s+(?:on\s+chronic\s+)?)?(?:decompensated\s+)?(?:systolic\s+|diastolic\s+)?heart failure", "DIAGNOSIS"),
    (r"HFrEF|HFpEF", "DIAGNOSIS"),
    (r"cardiomyopathy", "DIAGNOSIS"),
    (r"dilated cardiomyopathy", "DIAGNOSIS"),
    (r"ischemic cardiomyopathy", "DIAGNOSIS"),
    (r"myocarditis", "DIAGNOSIS"),

    # Sepsis (DRG 871)
    (r"septi(?:cemia|c shock)", "DIAGNOSIS"),
    (r"severe sepsis", "DIAGNOSIS"),
    (r"(?:hospital[- ]acquired|community[- ]acquired)\s+pneumonia", "DIAGNOSIS"),
    (r"(?:perforated\s+)?diverticulitis", "DIAGNOSIS"),
    (r"peritonitis", "DIAGNOSIS"),
    (r"bacteremia", "DIAGNOSIS"),

    # Psychoses (DRG 885)
    (r"schizophren(?:ia|iform)", "DIAGNOSIS"),
    (r"schizoaffective\s+disorder", "DIAGNOSIS"),
    (r"psychos[ie]s", "DIAGNOSIS"),
    (r"psychotic\s+features?", "DIAGNOSIS"),
    (r"bipolar\s+(?:I|II|1|2)?\s*disorder", "DIAGNOSIS"),
    (r"manic\s+episode", "DIAGNOSIS"),
    (r"\bmania\b", "DIAGNOSIS"),
    (r"(?:auditory|visual)\s+hallucinations?", "DIAGNOSIS"),
    (r"(?:nihilistic\s+)?delusions?", "DIAGNOSIS"),
    (r"disorganized\s+(?:speech|behavior|thinking)", "DIAGNOSIS"),

    # Renal (DRG 683)
    (r"(?:end[- ]stage\s+)?renal (?:disease|failure|insufficiency)", "DIAGNOSIS"),
    (r"\bESRD\b", "DIAGNOSIS"),
    (r"hyperkalemia", "DIAGNOSIS"),
    (r"uremic", "DIAGNOSIS"),
    (r"acute kidney injury", "DIAGNOSIS"),
    (r"\bAKI\b", "DIAGNOSIS"),
    (r"(?:lupus\s+)?nephritis", "DIAGNOSIS"),
    (r"nephropathy", "DIAGNOSIS"),
    (r"chronic kidney disease", "DIAGNOSIS"),
    (r"\bCKD\b", "DIAGNOSIS"),
    (r"hemodialysis", "DIAGNOSIS"),

    # Urinary infections (DRG 690)
    (r"(?:acute\s+)?pyelonephritis", "DIAGNOSIS"),
    (r"(?:acute\s+)?cystitis", "DIAGNOSIS"),
    (r"urinary tract infection|UTI", "DIAGNOSIS"),

    # Cellulitis (DRG 603)
    (r"cellulitis", "DIAGNOSIS"),
    (r"preseptal\s+cellulitis", "DIAGNOSIS"),

    # Joint replacement (DRG 470)
    (r"osteoarthritis", "DIAGNOSIS"),
    (r"total\s+(?:knee|hip)\s+arthroplasty", "PROCEDURE"),

    # GI hemorrhage (DRG 378)
    (r"(?:upper\s+)?gastrointestinal\s+(?:bleed|hemorrhage)", "DIAGNOSIS"),
    (r"GI\s+(?:bleed|hemorrhage)", "DIAGNOSIS"),
    (r"melena", "DIAGNOSIS"),
    (r"erosive esophagitis", "DIAGNOSIS"),

    # Digestive disorders (DRG 392)
    (r"esophagitis", "DIAGNOSIS"),
    (r"gastroenteritis", "DIAGNOSIS"),
    (r"gastritis", "DIAGNOSIS"),
    (r"gastropathy", "DIAGNOSIS"),
    (r"GERD", "DIAGNOSIS"),
    (r"peptic ulcer", "DIAGNOSIS"),
    (r"dyspepsia", "DIAGNOSIS"),
    (r"functional dyspepsia", "DIAGNOSIS"),
    (r"duodenitis", "DIAGNOSIS"),
]

PROCEDURE_PATTERNS = [
    (r"(?:exploratory\s+)?laparotom[y]", "PROCEDURE"),
    (r"arthroplasty", "PROCEDURE"),
    (r"cholecystectomy", "PROCEDURE"),
    (r"EGD|esophagogastroduodenoscopy", "PROCEDURE"),
    (r"hemodialysis|dialysis", "PROCEDURE"),
    (r"transfusion", "PROCEDURE"),
    (r"intubat(?:ed|ion)", "PROCEDURE"),
    (r"ECMO|extracorporeal membrane oxygenation", "PROCEDURE"),
]

LAB_PATTERNS = [
    (r"(?:hemoglobin|Hgb|Hb)\s*(?:was\s+|of\s+|=\s*)?(\d+\.?\d*)\s*(?:g/dL)?", "LAB"),
    (r"WBC\s*(?:count\s+)?(?:was\s+|of\s+|=\s*)?(\d+\.?\d*)\s*(?:K/uL)?", "LAB"),
    (r"(?:troponin|TnI|TnT)\s*(?:was\s+|of\s+)?(?:significantly\s+)?elevated", "LAB"),
    (r"(?:potassium|K)\s*(?:was\s+|of\s+|=\s*)?(\d+\.?\d*)\s*(?:mEq/L)?", "LAB"),
    (r"(?:creatinine|Cr)\s*(?:was\s+|of\s+)?(?:\d+\.?\d*)", "LAB"),
    (r"EF\s*(?:of\s+)?(\d+)\s*%", "LAB"),
    (r"(?:oxygen\s+saturation|SpO2|O2\s+sat)\s*(?:was\s+|of\s+)?(\d+)\s*%", "LAB"),
    (r"lactic\s+acid(?:osis)?", "LAB"),
    (r"platelet\s*(?:count)?\s*(?:of\s+)?(\d+)\s*(?:K/uL)?", "LAB"),
    (r"INR|PT/INR", "LAB"),
    (r"D-dimer", "LAB"),
]

MEDICATION_PATTERNS = [
    (r"(?:IV\s+)?furosemide", "MEDICATION"),
    (r"(?:IV\s+)?ceftriaxone", "MEDICATION"),
    (r"ciprofloxacin", "MEDICATION"),
    (r"(?:IV\s+)?vancomycin", "MEDICATION"),
    (r"piperacillin[- ]tazobactam", "MEDICATION"),
    (r"meropenem", "MEDICATION"),
    (r"metronidazole", "MEDICATION"),
    (r"risperidone", "MEDICATION"),
    (r"amiodarone", "MEDICATION"),
    (r"proton pump inhibitor|PPI|omeprazole|pantoprazole", "MEDICATION"),
    (r"(?:nor)?epinephrine", "MEDICATION"),
    (r"vasopressin", "MEDICATION"),
    (r"dobutamine", "MEDICATION"),
    (r"enoxaparin|rivaroxaban", "MEDICATION"),
]

NEGATION_CUES = [
    r"no\s+", r"not\s+", r"denies?\s+", r"denied\s+",
    r"without\s+", r"negative\s+for\s+", r"ruled\s+out\s+",
    r"absence\s+of\s+", r"no\s+evidence\s+of\s+",
]

# Qualifiers that downgrade MCC → CC (e.g., "mild AKI" is CC not MCC)
MCC_DOWNGRADE_CUES = [r"mild\s+", r"trace\s+", r"borderline\s+"]
_NEGATION_RE = re.compile(
    r"(?:" + "|".join(NEGATION_CUES) + r")(.{0,60})",
    re.IGNORECASE
)


def _check_negation(text: str, match_start: int, window: int = 40) -> bool:
    """Check if the entity at match_start is negated by a preceding cue."""
    prefix = text[max(0, match_start - window): match_start]
    for cue in NEGATION_CUES:
        if re.search(cue + r"\s*$", prefix, re.IGNORECASE):
            return True
    return False


def extract_facts(discharge_summary: str) -> List[ClinicalFact]:
    """
    Run all pattern banks over a discharge summary.
    Returns a list of ClinicalFact with unique IDs and offsets.
    """
    facts: List[ClinicalFact] = []
    seen_spans = set()
    counter = 0

    def _add(match, label, pattern_text):
        nonlocal counter
        span = (match.start(), match.end())
        if span in seen_spans:
            return
        seen_spans.add(span)
        counter += 1
        negated = _check_negation(discharge_summary, match.start())
        facts.append(ClinicalFact(
            fact_id=f"F{counter:03d}",
            text=match.group(0),
            label=label,
            start=match.start(),
            end=match.end(),
            negated=negated,
        ))

    # run all pattern banks
    all_patterns = (
        DIAGNOSIS_PATTERNS
        + PROCEDURE_PATTERNS
        + LAB_PATTERNS
        + MEDICATION_PATTERNS
    )
    for pattern, label in all_patterns:
        for m in re.finditer(pattern, discharge_summary, re.IGNORECASE):
            _add(m, label, pattern)

    def _check_mcc_downgrade(text: str, match_start: int, window: int = 20) -> bool:
        """Check if MCC marker is preceded by a downgrade cue (e.g. 'mild')."""
        prefix = text[max(0, match_start - window): match_start]
        for cue in MCC_DOWNGRADE_CUES:
            if re.search(cue + r"\s*$", prefix, re.IGNORECASE):
                return True
        return False

    # severity markers — scan independently (a span can be both DIAGNOSIS and SEVERITY)
    severity_seen = set()
    for pattern in MCC_MARKERS:
        for m in re.finditer(pattern, discharge_summary, re.IGNORECASE):
            span = (m.start(), m.end())
            if span not in severity_seen:
                severity_seen.add(span)
                seen_spans.add(span)
                counter += 1
                negated = _check_negation(discharge_summary, m.start())
                downgraded = _check_mcc_downgrade(discharge_summary, m.start())
                label = "SEVERITY_CC" if downgraded else "SEVERITY_MCC"
                facts.append(ClinicalFact(
                    fact_id=f"F{counter:03d}",
                    text=m.group(0),
                    label=label,
                    start=m.start(),
                    end=m.end(),
                    negated=negated,
                ))

    for pattern in CC_MARKERS:
        for m in re.finditer(pattern, discharge_summary, re.IGNORECASE):
            span = (m.start(), m.end())
            if span not in severity_seen:
                severity_seen.add(span)
                seen_spans.add(span)
                counter += 1
                facts.append(ClinicalFact(
                    fact_id=f"F{counter:03d}",
                    text=m.group(0),
                    label="SEVERITY_CC",
                    start=m.start(),
                    end=m.end(),
                    negated=_check_negation(discharge_summary, m.start()),
                ))

    # sort by position
    facts.sort(key=lambda f: f.start)
    return facts


def facts_to_evidence_map(facts: List[ClinicalFact]) -> dict:
    """
    Convert facts list into the structured evidence map that M1/M2 consume.
    Groups facts by label and flags severity level.
    """
    evidence = {
        "diagnoses": [],
        "procedures": [],
        "labs": [],
        "medications": [],
        "severity_markers": {"mcc": [], "cc": []},
        "all_facts": [],
    }

    for f in facts:
        fd = asdict(f)
        evidence["all_facts"].append(fd)

        if f.label == "DIAGNOSIS":
            evidence["diagnoses"].append(fd)
        elif f.label == "PROCEDURE":
            evidence["procedures"].append(fd)
        elif f.label == "LAB":
            evidence["labs"].append(fd)
        elif f.label == "MEDICATION":
            evidence["medications"].append(fd)
        elif f.label == "SEVERITY_MCC":
            evidence["severity_markers"]["mcc"].append(fd)
        elif f.label == "SEVERITY_CC":
            evidence["severity_markers"]["cc"].append(fd)

    evidence["has_mcc"] = any(
        not f.negated for f in facts if f.label == "SEVERITY_MCC"
    )
    evidence["has_cc"] = any(
        not f.negated for f in facts if f.label == "SEVERITY_CC"
    )
    evidence["n_facts"] = len(facts)

    return evidence


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Quick test with a sample discharge summary
    sample = """CHIEF COMPLAINT: 75-year-old male admitted with worsening shortness of breath, persistent cough, and leg swelling.
HISTORY OF PRESENT ILLNESS: Patient has a history of dilated cardiomyopathy (EF 15%), CAD, DM2, HTN, and CKD Stage 4.
HOSPITAL COURSE: Admitted with acute exacerbation of chronic systolic heart failure complicated by hospital-acquired pneumonia (HAP).
Developed severe sepsis with associated hypotensive shock, requiring initiation of norepinephrine for blood pressure support.
His baseline CKD worsened significantly, leading to acute kidney injury (AKI) requiring temporary hemodialysis.
Experienced an episode of atrial fibrillation with rapid ventricular response (AFib with RVR) requiring IV amiodarone.
DISCHARGE DIAGNOSIS: 1. Acute exacerbation of chronic systolic heart failure. 2. Severe sepsis with septic shock.
3. Hospital-acquired pneumonia. 4. Acute kidney injury requiring hemodialysis. 5. Atrial fibrillation."""

    facts = extract_facts(sample)
    emap = facts_to_evidence_map(facts)

    print(f"Extracted {len(facts)} clinical facts:")
    for f in facts:
        neg = " [NEGATED]" if f.negated else ""
        print(f"  {f.fact_id} [{f.label}] '{f.text}'{neg}")
    print(f"\nhas_mcc={emap['has_mcc']}, has_cc={emap['has_cc']}")
