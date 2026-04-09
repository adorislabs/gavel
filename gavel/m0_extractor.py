"""
M0 — Evidence Locking Layer (Non-Generative)

Extracts clinical facts from discharge summaries using pattern-based NER.
This module is intentionally NON-GENERATIVE: no LLM, no coding decisions.
It produces a locked evidence set that downstream modules must cite.

Design principles:
  1. Patterns are MEDICAL concepts, not DRG-specific
  2. Every fact gets a unique ID and character-level offsets
  3. Severity markers (MCC/CC) are detected independently of diagnoses
  4. Negation detection prevents citing ruled-out conditions
  5. Downstream modules CANNOT cite anything outside this set
"""
from __future__ import annotations
import re
from dataclasses import dataclass, asdict
from typing import List, Optional


# ---------------------------------------------------------------------------
# Fact dataclass
# ---------------------------------------------------------------------------
@dataclass
class ClinicalFact:
    fact_id: str
    text: str            # exact matched span from the source document
    category: str        # DIAGNOSIS | PROCEDURE | LAB | MEDICATION | SEVERITY_MCC | SEVERITY_CC
    start: int           # char offset start
    end: int             # char offset end
    negated: bool = False

    def to_dict(self):
        return asdict(self)


# ---------------------------------------------------------------------------
# Pattern banks — organized by MEDICAL category, not by DRG code
# ---------------------------------------------------------------------------

# ---- Diagnoses (general medical concepts) ----
DIAGNOSIS_PATTERNS = [
    # Cardiac
    r"(?:acute\s+(?:on\s+chronic\s+)?)?(?:decompensated\s+)?(?:systolic\s+|diastolic\s+)?(?:congestive\s+)?heart failure",
    r"\bHFrEF\b", r"\bHFpEF\b", r"\bCHF\b",
    r"(?:dilated|ischemic|hypertrophic)?\s*cardiomyopathy",
    r"myocarditis", r"endocarditis",
    r"cardiogenic shock",
    r"cardiac arrest",
    r"atrial fibrillation", r"\bAFib\b",
    r"coronary artery disease", r"\bCAD\b",

    # Sepsis / Infection
    r"(?:severe\s+)?sepsis", r"septicemia", r"septic shock",
    r"bacteremia", r"urosepsis",
    r"(?:hospital|community)[- ]acquired\s+pneumonia",
    r"pneumonia",
    r"(?:perforated\s+)?diverticulitis",
    r"peritonitis",
    r"meningitis",
    r"osteomyelitis",

    # Renal
    r"(?:end[- ]?stage\s+)?renal\s+(?:disease|failure|insufficiency)",
    r"acute kidney injury", r"\bAKI\b",
    r"chronic kidney disease", r"\bCKD\b(?:\s+stage\s+\d)?",
    r"\bESRD\b",
    r"(?:lupus\s+)?nephritis",
    r"nephropathy", r"nephrotic syndrome",
    r"hyperkalemia",
    r"uremi[ac]",

    # Urinary
    r"(?:acute\s+)?pyelonephritis",
    r"(?:acute\s+)?cystitis",
    r"urinary tract infection", r"\bUTI\b",

    # GI
    r"(?:upper\s+)?gastrointestinal\s+(?:bleed|hemorrhage)",
    r"\bGI\s+(?:bleed|hemorrhage)\b",
    r"melena", r"hematochezia", r"hematemesis",
    r"esophagitis", r"erosive esophagitis",
    r"gastroenteritis",
    r"gastritis", r"gastropathy",
    r"peptic ulcer",
    r"duodenitis",
    r"dyspepsia", r"functional dyspepsia",
    r"gastroparesis",
    r"\bGERD\b", r"gastroesophageal reflux",
    r"epigastric pain",

    # Skin
    r"(?:preseptal\s+|orbital\s+)?cellulitis",
    r"(?:skin|wound|soft tissue)\s+infection",
    r"abscess",

    # Orthopedic
    r"osteoarthritis",
    r"(?:hip|femoral neck|vertebral)\s+fracture",

    # Psychiatric
    r"schizophren(?:ia|iform)",
    r"schizoaffective\s+(?:disorder)?",
    r"psychos[ie]s",
    r"psychotic\s+features?",
    r"bipolar\s+(?:I+|1|2|II)?\s*(?:disorder)?",
    r"manic\s+episode", r"\bmania\b",
    r"(?:auditory|visual)\s+hallucinations?",
    r"(?:nihilistic\s+)?delusions?",
    r"disorganized\s+(?:speech|behavior|thinking)",
    r"catatoni[ac]",
    r"major\s+depressi(?:on|ve)",

    # Respiratory
    r"(?:acute\s+)?respiratory\s+(?:failure|distress)",
    r"\bARDS\b",
    r"\bCOPD\b", r"chronic obstructive pulmonary",
    r"pulmonary\s+(?:embolism|edema)",
    r"asthma(?:\s+exacerbation)?",

    # Metabolic / Endocrine
    r"(?:type\s*[12]\s+)?diabetes(?:\s+mellitus)?",
    r"\bDM\b\s*[12]?",
    r"diabetic ketoacidosis", r"\bDKA\b",
    r"hypertension", r"\bHTN\b",
    r"hyperlipidemia", r"dyslipidemia",
    r"hypothyroidism", r"hyperthyroidism",
    r"obesity",
    r"malnutrition",

    # Vascular
    r"deep\s+vein\s+thrombosis", r"\bDVT\b",
    r"peripheral\s+(?:artery|vascular)\s+disease",
    r"aortic\s+(?:aneurysm|dissection)",

    # Other common
    r"alcohol\s+(?:use\s+)?disorder",
    r"benign prostatic hyperplasia", r"\bBPH\b",
    r"mild cognitive impairment",
    r"anemia",
    r"blood loss anemia",
    r"iron deficiency anemia",
    r"thrombocytopenia",
    r"coagulopathy",
]

# ---- Procedures ----
PROCEDURE_PATTERNS = [
    r"(?:total\s+)?(?:knee|hip)\s+(?:arthroplasty|replacement)",
    r"arthroplasty",
    r"(?:exploratory\s+)?laparotomy",
    r"cholecystectomy",
    r"appendectomy",
    r"(?:EGD|esophagogastroduodenoscopy)",
    r"colonoscopy",
    r"(?:hemo)?dialysis",
    r"(?:blood\s+)?transfusion",
    r"intubat(?:ed|ion)",
    r"mechanical ventilation",
    r"\bECMO\b|extracorporeal membrane oxygenation",
    r"(?:cardiac\s+)?catheterization",
    r"angioplasty",
    r"(?:coronary\s+)?bypass",
    r"tracheostomy",
    r"thoracentesis",
    r"paracentesis",
    r"(?:lumbar\s+)?puncture",
    r"CT\s+(?:scan|angiogram)",
    r"MRI",
    r"echocardiogram",
]

# ---- Lab values ----
LAB_PATTERNS = [
    r"(?:hemoglobin|Hgb|Hb)\s*(?:was\s+|of\s+|=\s*|:\s*)?(\d+\.?\d*)\s*(?:g/dL)?",
    r"WBC\s*(?:count\s+)?(?:was\s+|of\s+|=\s*|:\s*)?(\d+\.?\d*)\s*(?:K/uL|x10\^9)?",
    r"(?:troponin|TnI|TnT)\s*(?:was\s+|of\s+)?(?:significantly\s+)?(?:elevated|\d)",
    r"(?:potassium|K\+?)\s*(?:was\s+|of\s+|=\s*|:\s*)?(\d+\.?\d*)\s*(?:mEq/L|mmol/L)?",
    r"(?:creatinine|Cr)\s*(?:was\s+|of\s+|=\s*|:\s*)?(\d+\.?\d*)",
    r"(?:BUN)\s*(?:was\s+|of\s+|=\s*|:\s*)?(\d+)",
    r"(?:lactate|lactic\s+acid)\s*(?:was\s+|of\s+|=\s*|:\s*)?(?:\d+\.?\d*)?(?:osis)?",
    r"lactic\s+acidosis",
    r"\bBNP\b\s*(?:was\s+|of\s+)?(?:elevated|\d)",
    r"EF\s*(?:of\s+|=\s*|:\s*)?(\d+)\s*%",
    r"ejection\s+fraction\s*(?:of\s+|=\s*|:\s*)?(\d+)\s*%",
    r"(?:(?:oxygen\s+)?saturation|SpO2|O2\s+sat)\s*(?:was\s+|of\s+|:\s*)?(\d+)\s*%",
    r"(?:INR|PT/INR)\s*(?:was\s+|of\s+|=\s*|:\s*)?(\d+\.?\d*)?",
    r"platelet\s*(?:count)?\s*(?:was\s+|of\s+|:\s*)?(\d+)\s*(?:K/uL)?",
    r"D-dimer",
    r"(?:blood\s+)?(?:glucose|sugar)\s*(?:was\s+|of\s+|:\s*)?(\d+)",
    r"(?:sodium|Na)\s*(?:was\s+|of\s+|:\s*)?(\d+)",
    r"(?:albumin)\s*(?:was\s+|of\s+|:\s*)?(\d+\.?\d*)",
]

# ---- Medications ----
MEDICATION_PATTERNS = [
    r"(?:IV\s+)?furosemide", r"(?:IV\s+)?lasix",
    r"(?:IV\s+)?ceftriaxone",
    r"ciprofloxacin", r"levofloxacin",
    r"(?:IV\s+)?vancomycin",
    r"piperacillin[- ]tazobactam", r"zosyn",
    r"meropenem", r"metronidazole",
    r"(?:IV\s+)?heparin", r"enoxaparin", r"rivaroxaban", r"warfarin",
    r"risperidone", r"olanzapine", r"quetiapine", r"haloperidol",
    r"lithium",
    r"amiodarone",
    r"metoprolol", r"carvedilol", r"lisinopril", r"enalapril",
    r"proton\s+pump\s+inhibitor|PPI|omeprazole|pantoprazole|esomeprazole",
    r"(?:nor)?epinephrine(?:\s+drip)?",
    r"vasopressin",
    r"dobutamine", r"milrinone",
    r"insulin",
    r"metformin",
    r"lorazepam", r"diazepam",
    r"morphine", r"fentanyl", r"hydromorphone",
]

# ---- Severity markers (independent of diagnosis) ----
# These classify the OVERALL severity, not a specific diagnosis.
MCC_MARKER_PATTERNS = [
    r"septic shock",
    r"cardiogenic shock",
    r"hemorrhagic shock",
    r"hypovolemic shock",
    r"(?:acute\s+)?respiratory failure",
    r"\bARDS\b", r"acute respiratory distress",
    r"\bDIC\b", r"disseminated intravascular coagulation",
    r"acute kidney injury", r"\bAKI\b",
    r"cardiac arrest", r"code blue",
    r"intubat(?:ed|ion)", r"mechanical ventilation",
    r"vasopressor[s]?",
    r"(?:nor)?epinephrine(?:\s+drip)?",
    r"vasopressin",
    r"\bECMO\b", r"extracorporeal membrane oxygenation",
    r"\bICU\b", r"intensive care",
    r"hemodialysis",
    r"multi[- ]?organ\s+(?:failure|dysfunction)",
    r"status epilepticus",
]

CC_MARKER_PATTERNS = [
    r"\bCOPD\b", r"chronic obstructive pulmonary",
    r"hypertension", r"\bHTN\b",
    r"(?:type\s*[12]\s+)?diabetes(?:\s+mellitus)?", r"\bDM\b\s*[12]?",
    r"chronic kidney disease", r"\bCKD\b",
    r"atrial fibrillation", r"\bAFib\b",
    r"anemia",
    r"obesity",
    r"dyslipidemia", r"hyperlipidemia",
    r"alcohol\s+(?:use\s+)?disorder",
    r"\bGERD\b", r"gastroesophageal reflux",
    r"hypothyroidism",
    r"\bBPH\b", r"benign prostatic hyperplasia",
    r"mild cognitive impairment",
    r"coronary artery disease", r"\bCAD\b",
    r"peripheral\s+(?:artery|vascular)\s+disease",
    r"malnutrition",
    r"\bDVT\b", r"deep vein thrombosis",
]


# ---- Negation detection ----
NEGATION_CUES = [
    r"no\s+", r"not\s+", r"denies?\s+", r"denied\s+",
    r"without\s+", r"negative\s+for\s+", r"ruled\s+out\s+",
    r"absence\s+of\s+", r"no\s+evidence\s+of\s+",
]

MCC_DOWNGRADE_CUES = [r"mild\s+", r"trace\s+", r"borderline\s+", r"resolving\s+"]


# ---------------------------------------------------------------------------
# Primary-diagnosis anchor extraction
# ---------------------------------------------------------------------------

# Map of diagnosis keywords → DRG group name (matches drg_rules.json group keys)
_PRIMARY_DX_SIGNALS: list[tuple[str, str]] = [
    # (pattern, drg_group_name)
    (r"heart failure|cardiomyopathy|HFrEF|HFpEF|CHF|decompensated heart", "heart_failure"),
    (r"sepsis|septic shock|bacteremia|urosepsis", "sepsis"),
    (r"renal failure|acute kidney injury|AKI|kidney injury|ESRD", "renal_failure"),
    (r"urinary tract infection|pyelonephritis|cystitis|UTI\b", "urinary_infection"),
    (r"gastrointestinal bleed|GI bleed|GI hemorrhage|melena|hematochezia|hematemesis", "gi_hemorrhage"),
    (r"cellulitis|skin infection|soft.tissue infection|abscess", "skin_infection"),
    (r"joint replacement|hip replacement|knee replacement|arthroplasty", "joint_replacement"),
    (r"psychosis|schizophrenia|bipolar|schizoaffective|hallucinations|delusions", "psychiatric"),
    (r"digestive|nausea|vomiting|diarrhea|gastroenteritis|abdominal pain|dyspepsia|gastroparesis", "digestive"),
]

# Sections in order of admission priority (highest = most indicative of primary dx)
_ADMISSION_SECTIONS = [
    r"(?:CHIEF\s+COMPLAINT|CHIEF COMPLAINT)\s*:?\s*(.{0,400}?)(?=\n[A-Z ]+:|$)",
    r"(?:HISTORY\s+OF\s+PRESENT\s+ILLNESS|HPI)\s*:?\s*(.{0,500}?)(?=\n[A-Z ]+:|$)",
    r"(?:ADMISSION\s+DIAGNOSIS|ADMITTING\s+DIAGNOSIS)\s*:?\s*(.{0,300}?)(?=\n[A-Z ]+:|$)",
]


def extract_primary_dx(discharge_summary: str) -> Optional[str]:
    """
    Heuristically determine the DRG group most likely representing
    the primary reason for admission, based on the chief complaint
    and HPI sections.

    Returns a drg_group name (e.g. "heart_failure") or None if unclear.
    This is a soft signal — used only as M3 tiebreaker when multiple DRGs are proved.
    """
    # Pull the admission-relevant text (first ~600 chars of chief complaint + HPI)
    admission_text = ""
    for section_pat in _ADMISSION_SECTIONS:
        m = re.search(section_pat, discharge_summary, re.IGNORECASE | re.DOTALL)
        if m:
            admission_text += " " + m.group(1)
    if not admission_text:
        admission_text = discharge_summary[:500]

    admission_text = admission_text.strip()

    # Score each group by number of signal matches in admission text
    scores: dict[str, int] = {}
    for pattern, group in _PRIMARY_DX_SIGNALS:
        hits = len(re.findall(pattern, admission_text, re.IGNORECASE))
        if hits:
            scores[group] = scores.get(group, 0) + hits

    if not scores:
        return None

    # Return the highest scoring group
    return max(scores, key=lambda g: scores[g])


# ---------------------------------------------------------------------------
# Extraction engine
# ---------------------------------------------------------------------------

def _check_prefix(text: str, match_start: int, cues: list, window: int = 30) -> bool:
    """Check if any cue appears in the prefix window before a match."""
    prefix = text[max(0, match_start - window): match_start]
    for cue in cues:
        if re.search(cue + r"\s*$", prefix, re.IGNORECASE):
            return True
    return False


def extract_facts(discharge_summary: str) -> List[ClinicalFact]:
    """
    Extract all clinical facts from a discharge summary.
    Returns facts with unique IDs and character-level offsets.
    """
    facts: List[ClinicalFact] = []
    seen_spans: set = set()
    counter = 0

    def _add(match: re.Match, category: str) -> Optional[ClinicalFact]:
        nonlocal counter
        span = (match.start(), match.end())
        if span in seen_spans:
            return None
        seen_spans.add(span)
        counter += 1
        negated = _check_prefix(discharge_summary, match.start(), NEGATION_CUES)
        fact = ClinicalFact(
            fact_id=f"F{counter:03d}",
            text=match.group(0),
            category=category,
            start=match.start(),
            end=match.end(),
            negated=negated,
        )
        facts.append(fact)
        return fact

    # 1. Extract diagnoses, procedures, labs, medications
    for pattern in DIAGNOSIS_PATTERNS:
        for m in re.finditer(pattern, discharge_summary, re.IGNORECASE):
            _add(m, "DIAGNOSIS")

    for pattern in PROCEDURE_PATTERNS:
        for m in re.finditer(pattern, discharge_summary, re.IGNORECASE):
            _add(m, "PROCEDURE")

    for pattern in LAB_PATTERNS:
        for m in re.finditer(pattern, discharge_summary, re.IGNORECASE):
            _add(m, "LAB")

    for pattern in MEDICATION_PATTERNS:
        for m in re.finditer(pattern, discharge_summary, re.IGNORECASE):
            _add(m, "MEDICATION")

    # 2. Severity markers — scanned INDEPENDENTLY of diagnoses
    #    (same text span CAN be both a DIAGNOSIS and a SEVERITY marker)
    severity_seen: set = set()

    for pattern in MCC_MARKER_PATTERNS:
        for m in re.finditer(pattern, discharge_summary, re.IGNORECASE):
            span = (m.start(), m.end())
            if span in severity_seen:
                continue
            severity_seen.add(span)
            counter += 1
            negated = _check_prefix(discharge_summary, m.start(), NEGATION_CUES)
            downgraded = _check_prefix(discharge_summary, m.start(), MCC_DOWNGRADE_CUES)
            category = "SEVERITY_CC" if downgraded else "SEVERITY_MCC"
            facts.append(ClinicalFact(
                fact_id=f"F{counter:03d}",
                text=m.group(0),
                category=category,
                start=m.start(),
                end=m.end(),
                negated=negated,
            ))

    for pattern in CC_MARKER_PATTERNS:
        for m in re.finditer(pattern, discharge_summary, re.IGNORECASE):
            span = (m.start(), m.end())
            if span in severity_seen:
                continue
            severity_seen.add(span)
            counter += 1
            negated = _check_prefix(discharge_summary, m.start(), NEGATION_CUES)
            facts.append(ClinicalFact(
                fact_id=f"F{counter:03d}",
                text=m.group(0),
                category="SEVERITY_CC",
                start=m.start(),
                end=m.end(),
                negated=negated,
            ))

    # Sort by document position
    facts.sort(key=lambda f: f.start)
    return facts


def build_evidence_map(facts: List[ClinicalFact], discharge_summary: str = "") -> dict:
    """
    Build a structured evidence map from extracted facts.
    Pass discharge_summary to enable primary-dx anchoring (used by M3 tiebreaker).
    """
    active = [f for f in facts if not f.negated]

    diagnoses = [f for f in active if f.category == "DIAGNOSIS"]
    procedures = [f for f in active if f.category == "PROCEDURE"]
    labs = [f for f in active if f.category == "LAB"]
    medications = [f for f in active if f.category == "MEDICATION"]
    mcc_markers = [f for f in active if f.category == "SEVERITY_MCC"]
    cc_markers = [f for f in active if f.category == "SEVERITY_CC"]

    # Build text lists for easy matching downstream
    diagnosis_texts = list({f.text.lower() for f in diagnoses})
    procedure_texts = list({f.text.lower() for f in procedures})

    return {
        "facts": [f.to_dict() for f in facts],
        "active_facts": [f.to_dict() for f in active],
        "diagnoses": [f.to_dict() for f in diagnoses],
        "procedures": [f.to_dict() for f in procedures],
        "labs": [f.to_dict() for f in labs],
        "medications": [f.to_dict() for f in medications],
        "mcc_markers": [f.to_dict() for f in mcc_markers],
        "cc_markers": [f.to_dict() for f in cc_markers],
        "diagnosis_texts": diagnosis_texts,
        "procedure_texts": procedure_texts,
        "has_mcc": len(mcc_markers) > 0,
        "has_cc": len(cc_markers) > 0,
        "n_facts": len(facts),
        "n_active": len(active),
        "negated_facts": [f.to_dict() for f in facts if f.negated],
        "primary_dx_group": extract_primary_dx(discharge_summary) if discharge_summary else None,
    }


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    sample = """CHIEF COMPLAINT: 78-year-old female with right flank pain, dysuria, fever.
    HISTORY: Patient with type 2 diabetes mellitus and hypertension. Presented with
    acute pyelonephritis. WBC count of 14.2 K/uL. Creatinine 1.1. Started on
    IV ceftriaxone. No evidence of sepsis. Denied chest pain.
    """
    facts = extract_facts(sample)
    ev = build_evidence_map(facts)
    print(f"Extracted {len(facts)} facts ({ev['n_active']} active)")
    for f in facts:
        neg = " [NEGATED]" if f.negated else ""
        print(f"  {f.fact_id} [{f.category}] '{f.text}'{neg}")
    print(f"\nhas_mcc={ev['has_mcc']}, has_cc={ev['has_cc']}")
