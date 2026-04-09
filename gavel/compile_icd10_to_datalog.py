#!/usr/bin/env python3
"""
compile_icd10_to_datalog.py  —  GAVEL ICD-10-CM → Datalog Compiler

Compiles ICD-10-CM coding rules into Prolog/Datalog format for the 10
target DRG codes used by GAVEL's M3 logic engine.

Knowledge sources
-----------------
  • Embedded curated KB: Excludes1/2, Code-first, CC/MCC for target DRGs
  • Optional CMS ICD-10-CM Tabular XML (2024/2025) for extended coverage
    Download: https://www.cms.gov/medicare/coding-billing/icd-10-codes
    File:     icd10cm_tabular_YYYY.xml  (top-level <ICD10CM.tabular> root)

Outputs (all relative to --out-dir, default = gavel/data/)
-----------------------------------------------------------
  drg_rules.pl           Prolog/Datalog fact + rule file
  icd10_supplement.json  JSON extension that drg_rules.json can import
  ../datalog_slide.tex   Beamer slide in slides.tex format (one frame)

Usage
-----
  python compile_icd10_to_datalog.py
  python compile_icd10_to_datalog.py --xml icd10cm_tabular_2025.xml
  python compile_icd10_to_datalog.py --out-dir /path/to/gavel/data
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import date
from typing import Dict, List, Optional, Tuple

# ─────────────────────────────────────────────────────────────────────────────
# 0.  TARGET DRGS
# ─────────────────────────────────────────────────────────────────────────────

TARGET_DRGS = {291, 292, 378, 392, 470, 603, 683, 690, 871, 872, 885}

DRG_META: Dict[int, dict] = {
    291: {"name": "Heart Failure & Shock with MCC",                         "mdc": 5,  "severity": "MCC",        "group": "heart_failure"},
    292: {"name": "Heart Failure & Shock with CC",                          "mdc": 5,  "severity": "CC",         "group": "heart_failure"},
    378: {"name": "GI Hemorrhage with CC",                                  "mdc": 6,  "severity": "CC",         "group": "gi_hemorrhage"},
    392: {"name": "Esophagitis/Gastroenteritis/Digestive Disorders w/o MCC","mdc": 6,  "severity": "CC_OR_NONE", "group": "digestive"},
    470: {"name": "Major Joint Replacement without MCC",                    "mdc": 8,  "severity": "CC_OR_NONE", "group": "joint_replacement"},
    603: {"name": "Cellulitis without MCC",                                 "mdc": 9,  "severity": "CC_OR_NONE", "group": "cellulitis"},
    683: {"name": "Renal Failure with CC",                                  "mdc": 11, "severity": "CC",         "group": "renal_failure"},
    690: {"name": "Kidney & UTI without MCC",                               "mdc": 11, "severity": "CC_OR_NONE", "group": "kidney_uti"},
    871: {"name": "Septicemia/Severe Sepsis w/o MV >96hr with MCC",         "mdc": 18, "severity": "MCC",        "group": "sepsis"},
    872: {"name": "Septicemia/Severe Sepsis w/o MV >96hr w/o MCC",          "mdc": 18, "severity": "CC_OR_NONE", "group": "sepsis"},
    885: {"name": "Psychoses",                                               "mdc": 19, "severity": "ANY",        "group": "psychoses"},
}

# ─────────────────────────────────────────────────────────────────────────────
# 1.  EMBEDDED ICD-10-CM KNOWLEDGE BASE  (curated for target DRG ranges)
# ─────────────────────────────────────────────────────────────────────────────

# Each entry: code → (description, is_mcc_primary, is_cc_primary)
# is_mcc/is_cc = True means this code itself acts as MCC/CC when secondary dx

ICD10_BY_GROUP: Dict[str, Dict[str, Tuple[str, bool, bool]]] = {

    # ── Heart Failure (DRG 291/292)  ─────────────────────────────────────
    "heart_failure": {
        "I50.1":   ("Left ventricular failure, unspecified",                  False, False),
        "I50.20":  ("Unspecified systolic (congestive) heart failure",         False, False),
        "I50.21":  ("Acute systolic (congestive) heart failure",               False, False),
        "I50.22":  ("Chronic systolic (congestive) heart failure",             False, False),
        "I50.23":  ("Acute on chronic systolic (congestive) heart failure",    False, False),
        "I50.30":  ("Unspecified diastolic (congestive) heart failure",        False, False),
        "I50.31":  ("Acute diastolic (congestive) heart failure",              False, False),
        "I50.32":  ("Chronic diastolic (congestive) heart failure",            False, False),
        "I50.33":  ("Acute on chronic diastolic (congestive) heart failure",   False, False),
        "I50.40":  ("Combined systolic & diastolic HF, unspecified",           False, False),
        "I50.41":  ("Acute combined systolic & diastolic HF",                  False, False),
        "I50.42":  ("Chronic combined systolic & diastolic HF",                False, False),
        "I50.43":  ("Acute on chronic combined systolic & diastolic HF",       False, False),
        "I50.810": ("Right heart failure, unspecified",                        False, False),
        "I50.811": ("Acute right heart failure",                               False, False),
        "I50.812": ("Chronic right heart failure",                             False, False),
        "I50.813": ("Acute on chronic right heart failure",                    False, False),
        "I50.814": ("Right heart failure due to left heart failure",           False, False),
        "I50.82":  ("Biventricular heart failure",                             False, False),
        "I50.83":  ("High output heart failure",                               False, False),
        "I50.84":  ("End stage heart failure",                                 True,  False),
        "I50.89":  ("Other heart failure",                                     False, False),
        "I50.9":   ("Heart failure, unspecified",                              False, False),
        "R57.0":   ("Cardiogenic shock",                                       True,  False),
        "R57.1":   ("Hypovolemic shock",                                       True,  False),
        "R57.9":   ("Shock, unspecified",                                      True,  False),
    },

    # ── Sepsis (DRG 871/872)  ────────────────────────────────────────────
    "sepsis": {
        "A40.0":   ("Sepsis due to streptococcus, group A",                    True,  False),
        "A40.1":   ("Sepsis due to streptococcus, group B",                    True,  False),
        "A40.3":   ("Sepsis due to Streptococcus pneumoniae",                  True,  False),
        "A40.8":   ("Other streptococcal sepsis",                              True,  False),
        "A40.9":   ("Streptococcal sepsis, unspecified",                       True,  False),
        "A41.01":  ("Sepsis due to Methicillin susceptible Staphylococcus aureus", True, False),
        "A41.02":  ("Sepsis due to Methicillin resistant Staphylococcus aureus",   True, False),
        "A41.1":   ("Sepsis due to other specified Staphylococcus",            True,  False),
        "A41.2":   ("Sepsis due to unspecified Staphylococcus",                True,  False),
        "A41.3":   ("Sepsis due to Hemophilus influenzae",                     True,  False),
        "A41.4":   ("Sepsis due to anaerobes",                                 True,  False),
        "A41.50":  ("Gram-negative sepsis, unspecified",                       True,  False),
        "A41.51":  ("Sepsis due to Escherichia coli",                          True,  False),
        "A41.52":  ("Sepsis due to Pseudomonas",                               True,  False),
        "A41.53":  ("Sepsis due to Serratia",                                  True,  False),
        "A41.54":  ("Sepsis due to Acinetobacter baumannii",                   True,  False),
        "A41.59":  ("Other Gram-negative sepsis",                              True,  False),
        "A41.81":  ("Sepsis due to Enterococcus",                              True,  False),
        "A41.89":  ("Other specified sepsis",                                  True,  False),
        "A41.9":   ("Sepsis, unspecified organism",                            True,  False),
        "R65.20":  ("Severe sepsis without septic shock",                      True,  False),
        "R65.21":  ("Severe sepsis with septic shock",                         True,  False),
    },

    # ── GI Hemorrhage (DRG 377/378)  ─────────────────────────────────────
    "gi_hemorrhage": {
        "K25.0":   ("Gastric ulcer, acute with hemorrhage",                    False, True),
        "K25.2":   ("Gastric ulcer, acute with both hemorrhage and perforation", False, True),
        "K25.4":   ("Gastric ulcer, chronic with hemorrhage",                  False, True),
        "K26.0":   ("Duodenal ulcer, acute with hemorrhage",                   False, True),
        "K26.4":   ("Duodenal ulcer, chronic with hemorrhage",                 False, True),
        "K27.0":   ("Peptic ulcer, unspecified, acute with hemorrhage",        False, True),
        "K28.0":   ("Gastrojejunal ulcer, acute with hemorrhage",              False, True),
        "K57.01":  ("Diverticulosis of sm intestine with perforation/abscess and bleeding", False, True),
        "K57.11":  ("Diverticulosis of large intestine with bleeding",         False, True),
        "K57.31":  ("Diverticulosis of large intestine with bleeding NOS",     False, True),
        "K92.0":   ("Hematemesis",                                             False, True),
        "K92.1":   ("Melena",                                                  False, True),
        "K92.2":   ("Gastrointestinal hemorrhage, unspecified",               False, True),
        "K22.11":  ("Ulcer of esophagus with bleeding",                        False, True),
        "I85.01":  ("Esophageal varices with bleeding",                        True,  False),
    },

    # ── Digestive Disorders (DRG 391/392)  ────────────────────────────────
    "digestive": {
        "K21.0":   ("Gastro-esophageal reflux disease with esophagitis",       False, True),
        "K21.9":   ("Gastro-esophageal reflux disease without esophagitis",    False, False),
        "K20.0":   ("Eosinophilic esophagitis",                                False, True),
        "K20.9":   ("Esophagitis, unspecified",                                False, True),
        "K29.00":  ("Acute gastritis without bleeding",                        False, False),
        "K29.01":  ("Acute gastritis with bleeding",                           False, True),
        "K29.70":  ("Gastritis, unspecified, without bleeding",                False, False),
        "K52.9":   ("Noninfective gastroenteritis and colitis, unspecified",   False, False),
        "K30":     ("Functional dyspepsia",                                    False, False),
        "K31.84":  ("Gastroparesis",                                           False, True),
    },

    # ── Joint Replacement (DRG 469/470)  ─────────────────────────────────
    "joint_replacement": {
        "Z96.641": ("Presence of right artificial hip joint",                  False, False),
        "Z96.642": ("Presence of left artificial hip joint",                   False, False),
        "Z96.649": ("Presence of unspecified artificial hip joint",            False, False),
        "Z96.651": ("Presence of right artificial knee joint",                 False, False),
        "Z96.652": ("Presence of left artificial knee joint",                  False, False),
        "Z96.659": ("Presence of unspecified artificial knee joint",           False, False),
        "M17.11":  ("Unilateral primary osteoarthritis, right knee",           False, False),
        "M17.12":  ("Unilateral primary osteoarthritis, left knee",            False, False),
        "M17.31":  ("Unilateral post-traumatic osteoarthritis, right knee",    False, False),
        "M17.32":  ("Unilateral post-traumatic osteoarthritis, left knee",     False, False),
        "M16.11":  ("Unilateral primary osteoarthritis, right hip",            False, False),
        "M16.12":  ("Unilateral primary osteoarthritis, left hip",             False, False),
        "M16.51":  ("Unilateral post-traumatic osteoarthritis, right hip",     False, False),
        "M16.52":  ("Unilateral post-traumatic osteoarthritis, left hip",      False, False),
    },

    # ── Cellulitis (DRG 602/603)  ─────────────────────────────────────────
    "cellulitis": {
        "L03.011": ("Cellulitis of right finger",                              False, True),
        "L03.012": ("Cellulitis of left finger",                               False, True),
        "L03.019": ("Cellulitis of finger, unspecified",                       False, True),
        "L03.111": ("Cellulitis of right axilla",                              False, True),
        "L03.112": ("Cellulitis of left axilla",                               False, True),
        "L03.113": ("Cellulitis of right upper limb",                          False, True),
        "L03.114": ("Cellulitis of left upper limb",                           False, True),
        "L03.115": ("Cellulitis of right lower limb",                          False, True),
        "L03.116": ("Cellulitis of left lower limb",                           False, True),
        "L03.211": ("Cellulitis of face",                                      False, True),
        "L03.311": ("Cellulitis of abdominal wall",                            False, True),
        "L03.313": ("Cellulitis of back [any part, except buttock]",           False, True),
        "L03.317": ("Cellulitis of buttock",                                   False, True),
        "L03.319": ("Cellulitis of trunk, unspecified",                        False, True),
        "L03.90":  ("Cellulitis, unspecified",                                 False, True),
        "L03.91":  ("Acute lymphangitis, unspecified",                         False, True),
        "L02.01":  ("Cutaneous abscess of face",                               False, True),
        "L02.211": ("Cutaneous abscess of abdominal wall",                     False, True),
        "L02.31":  ("Cutaneous abscess of buttock",                            False, True),
        "L02.611": ("Cutaneous abscess of right foot",                         False, True),
        "L02.619": ("Cutaneous abscess of foot, unspecified",                  False, True),
    },

    # ── Kidney & UTI (DRG 689/690)  ──────────────────────────────────────
    "kidney_uti": {
        "N10":     ("Acute pyelonephritis",                                    False, True),
        "N11.0":   ("Nonobstructive reflux-associated chronic pyelonephritis", False, True),
        "N11.1":   ("Chronic obstructive pyelonephritis",                      False, True),
        "N11.8":   ("Other chronic tubulo-interstitial nephritis",             False, True),
        "N11.9":   ("Chronic tubulo-interstitial nephritis, unspecified",      False, True),
        "N12":     ("Tubulo-interstitial nephritis, NOS",                      False, True),
        "N13.6":   ("Pyonephrosis",                                            False, True),
        "N30.00":  ("Acute cystitis without hematuria",                        False, True),
        "N30.01":  ("Acute cystitis with hematuria",                           False, True),
        "N30.10":  ("Interstitial cystitis (chronic) without hematuria",       False, True),
        "N30.40":  ("Irradiation cystitis without hematuria",                  False, True),
        "N30.80":  ("Other cystitis without hematuria",                        False, True),
        "N30.90":  ("Cystitis, unspecified without hematuria",                 False, True),
        "N39.0":   ("Urinary tract infection, site not specified",             False, True),
    },

    # ── Renal Failure (DRG 682/683/684)  ─────────────────────────────────
    "renal_failure": {
        "N17.0":   ("Acute kidney failure with tubular necrosis",              True,  False),
        "N17.1":   ("Acute kidney failure with acute cortical necrosis",       True,  False),
        "N17.2":   ("Acute kidney failure with medullary necrosis",            True,  False),
        "N17.8":   ("Other acute kidney failure",                              True,  False),
        "N17.9":   ("Acute kidney failure, unspecified",                       True,  False),
        "N18.1":   ("Chronic kidney disease, stage 1",                         False, True),
        "N18.2":   ("Chronic kidney disease, stage 2 (mild)",                  False, True),
        "N18.30":  ("Chronic kidney disease, stage 3 unspecified",             False, True),
        "N18.31":  ("Chronic kidney disease, stage 3a",                        False, True),
        "N18.32":  ("Chronic kidney disease, stage 3b",                        False, True),
        "N18.4":   ("Chronic kidney disease, stage 4 (severe)",                True,  False),
        "N18.5":   ("Chronic kidney disease, stage 5",                         True,  False),
        "N18.6":   ("End-stage renal disease",                                 True,  False),
        "N18.9":   ("Chronic kidney disease, unspecified",                     False, True),
        "N19":     ("Unspecified kidney failure",                               False, True),
        "Z99.2":   ("Dependence on renal dialysis",                            False, True),
    },

    # ── Psychoses (DRG 885)  ─────────────────────────────────────────────
    "psychoses": {
        "F20.0":   ("Paranoid schizophrenia",                                  False, True),
        "F20.1":   ("Disorganized schizophrenia",                              False, True),
        "F20.2":   ("Catatonic schizophrenia",                                 False, True),
        "F20.3":   ("Undifferentiated schizophrenia",                          False, True),
        "F20.5":   ("Residual schizophrenia",                                  False, True),
        "F20.81":  ("Schizophreniform disorder",                               False, True),
        "F20.89":  ("Other schizophrenia",                                     False, True),
        "F20.9":   ("Schizophrenia, unspecified",                              False, True),
        "F25.0":   ("Schizoaffective disorder, bipolar type",                  False, True),
        "F25.1":   ("Schizoaffective disorder, depressive type",               False, True),
        "F25.8":   ("Other schizoaffective disorders",                         False, True),
        "F25.9":   ("Schizoaffective disorder, unspecified",                   False, True),
        "F31.2":   ("Bipolar I, current episode manic with psychotic features",False, True),
        "F31.5":   ("Bipolar I, current episode depressed with psychotic features", False, True),
        "F31.64":  ("Bipolar I, current episode mixed with psychotic features",False, True),
        "F32.3":   ("Major depressive disorder, single episode, severe with psychosis", False, True),
        "F33.3":   ("Major depressive disorder, recurrent, severe with psychosis",       False, True),
        "F06.0":   ("Psychotic disorder with hallucinations due to known physiological condition", False, True),
        "F06.2":   ("Psychotic disorder with delusions due to known physiological condition",      False, True),
    },
}

# ── DRG → group mapping for lookup  ──────────────────────────────────────────
DRG_TO_GROUP: Dict[int, str] = {drg: meta["group"] for drg, meta in DRG_META.items()}

# ─────────────────────────────────────────────────────────────────────────────
# 2.  EXCLUDES1 / EXCLUDES2 / CODE-FIRST  (curated from ICD-10-CM 2025)
# ─────────────────────────────────────────────────────────────────────────────

# (code_a, code_b, rationale)  — symmetric for excludes1/excludes2
EXCLUDES1: List[Tuple[str, str, str]] = [
    # Heart failure subtype conflicts
    ("I50.1",  "I50.20", "LV failure vs systolic HF: use the most specific subtype"),
    ("I50.1",  "I50.30", "LV failure vs diastolic HF: use the most specific subtype"),
    ("I50.1",  "I50.40", "LV failure vs combined HF: combined already implies LV"),
    # Sepsis vs bacteremia: conceptually distinct, cannot be dual-coded
    ("A41.9",  "R78.81", "Sepsis vs bacteremia NOS: sepsis supersedes bacteremia"),
    ("A40.9",  "R78.81", "Streptococcal sepsis vs bacteremia: sepsis is higher specificity"),
    # Severe sepsis modifiers are mutually exclusive
    ("R65.20", "R65.21", "Severe sepsis w/o shock vs w/ shock: choose one"),
    # Acute vs chronic pyelonephritis (same encounter)
    ("N10",    "N11.9",  "Acute pyelonephritis vs chronic: cannot be simultaneous"),
    # Redundant renal failure codes
    ("N17.9",  "N19",    "AKI (unspecified) vs unspecified renal failure: AKI is more specific"),
    # Schizophrenia vs schizoaffective: use most specific
    ("F20.9",  "F25.9",  "Schizophrenia NOS vs schizoaffective NOS: use most specific diagnosis"),
    # Cellulitis site specificity
    ("L03.90", "L03.319","Cellulitis unspecified vs trunk unspecified: use specific site"),
    # GI hemorrhage vs melena/hematemesis (symptom vs condition)
    ("K92.2",  "K92.0",  "GI hemorrhage unspecified vs hematemesis: code both only if distinct"),
    ("K92.2",  "K92.1",  "GI hemorrhage unspecified vs melena: code the specific manifestation"),
]

EXCLUDES2: List[Tuple[str, str, str]] = [
    # Heart failure + hypertension combination codes
    ("I50.9",  "I11.0",  "HF + hypertensive HF: if HTN is causal use I11.0 as principal; note both"),
    ("I50.9",  "I13.0",  "HF + hypertensive CKD+HF: use combination code I13.x; note HF separately"),
    # Sepsis + source infection (dual-code both)
    ("A41.9",  "J18.9",  "Sepsis + pneumonia: code both when pneumonia is documented source"),
    ("A41.9",  "N39.0",  "Sepsis + UTI: code both when UTI is the identified source"),
    ("A41.9",  "L03.90", "Sepsis + cellulitis: code both when skin infection is source"),
    # Acute-on-chronic kidney disease (code both)
    ("N17.9",  "N18.9",  "AKI superimposed on CKD: code both"),
    ("N17.9",  "N18.4",  "AKI on CKD stage 4: code both (N17.9 + N18.4)"),
    ("N17.9",  "N18.5",  "AKI on CKD stage 5: code both (N17.9 + N18.5)"),
    # CKD + hypertension combination
    ("N18.9",  "I12.9",  "CKD + hypertensive CKD: use combination I12.x; note CKD stage separately"),
    # Psychosis + substance use (independent diagnoses)
    ("F20.9",  "F19.959","Schizophrenia + poly-substance use: code both when independent"),
    ("F20.9",  "F10.20", "Schizophrenia + alcohol dependence: code both when independent"),
    # Cellulitis + diabetes complications
    ("L03.90", "E11.621","Cellulitis + type 2 DM with foot ulcer: code both"),
    # Joint replacement + underlying condition
    ("Z96.651","M17.11", "Knee prosthesis + osteoarthritis right knee: code both"),
    ("Z96.641","M16.11", "Hip prosthesis + osteoarthritis right hip: code both"),
    # UTI + pyelonephritis (if both documented)
    ("N39.0",  "N10",    "UTI + acute pyelonephritis: code pyelonephritis first; UTI is less specific"),
    # GERD + esophagitis
    ("K21.9",  "K20.9",  "GERD without esophagitis + esophagitis: if esophagitis present, use K21.0"),
]

# (secondary_or_manifestation_code, required_primary_code, rationale)
CODE_FIRST: List[Tuple[str, str, str]] = [
    ("R65.20", "A41.9",  "Severe sepsis: code underlying organism (A41.x) before R65.20"),
    ("R65.20", "A40.9",  "Severe sepsis: streptococcal sepsis coded before R65.20"),
    ("R65.21", "A41.9",  "Septic shock: sequencing after causative sepsis code (A41.x)"),
    ("R65.21", "A40.9",  "Septic shock: sequencing after streptococcal sepsis"),
    ("I50.22", "I11.0",  "Chronic systolic HF due to HTN: sequence I11.0 first"),
    ("I50.32", "I11.0",  "Chronic diastolic HF due to HTN: sequence I11.0 first"),
    ("N17.9",  "N18.31", "AKI on CKD 3a: sequence the CKD stage first"),
    ("N17.9",  "N18.32", "AKI on CKD 3b: sequence the CKD stage first"),
    ("N17.9",  "N18.4",  "AKI on CKD 4: sequence CKD stage 4 first"),
    ("N17.9",  "N18.5",  "AKI on CKD 5 / ESRD: sequence CKD stage first"),
    ("N18.6",  "Z99.2",  "ESRD: also assign Z99.2 when patient is on dialysis"),
    ("F06.0",  "G20",    "Psychotic d/o due to Parkinson's: sequence the neurological cause first"),
    ("F06.2",  "G20",    "Psychotic d/o with delusions due to Parkinson's: sequence cause first"),
    ("L03.115","E11.621","Diabetic lower-limb cellulitis: sequence diabetes complication code first"),
]

# ─────────────────────────────────────────────────────────────────────────────
# 3.  MS-DRG v42 CC/MCC SECONDARY DIAGNOSIS DESIGNATIONS
#     When these appear as a *secondary* dx they elevate DRG severity
# ─────────────────────────────────────────────────────────────────────────────

SECONDARY_SEVERITY: Dict[str, Tuple[str, str]] = {
    # Major complications / comorbidities (MCCs)
    "J96.00": ("Acute respiratory failure, unspecified whether hypoxia/hypercapnia", "MCC"),
    "J96.01": ("Acute respiratory failure with hypoxia",                              "MCC"),
    "J96.02": ("Acute respiratory failure with hypercapnia",                          "MCC"),
    "J80":    ("Acute respiratory distress syndrome (ARDS)",                          "MCC"),
    "R57.0":  ("Cardiogenic shock",                                                   "MCC"),
    "R57.1":  ("Hypovolemic shock",                                                   "MCC"),
    "I46.9":  ("Cardiac arrest, cause unspecified",                                   "MCC"),
    "R65.21": ("Severe sepsis with septic shock",                                     "MCC"),
    "I50.84": ("End stage heart failure",                                             "MCC"),
    "N17.0":  ("Acute kidney failure with tubular necrosis",                          "MCC"),
    "N18.5":  ("Chronic kidney disease, stage 5",                                     "MCC"),
    "N18.6":  ("End-stage renal disease",                                             "MCC"),
    "D65":    ("Disseminated intravascular coagulation (DIC)",                        "MCC"),
    "K72.01": ("Acute hepatic failure with coma",                                     "MCC"),
    "G93.41": ("Metabolic encephalopathy",                                            "MCC"),
    "I85.01": ("Esophageal varices with bleeding",                                    "MCC"),
    "A41.01": ("Sepsis due to MSSA",                                                  "MCC"),
    "A41.02": ("Sepsis due to MRSA",                                                  "MCC"),
    # Complications / comorbidities (CCs)
    "J44.1":  ("COPD with acute exacerbation",                                        "CC"),
    "J44.0":  ("COPD with acute lower respiratory infection",                         "CC"),
    "I10":    ("Essential (primary) hypertension",                                    "CC"),
    "E11.9":  ("Type 2 diabetes mellitus without complication",                       "CC"),
    "E11.65": ("Type 2 diabetes mellitus with hyperglycemia",                         "CC"),
    "E11.621":("Type 2 diabetes mellitus with foot ulcer",                            "CC"),
    "N18.30": ("Chronic kidney disease, stage 3 unspecified",                         "CC"),
    "N18.31": ("Chronic kidney disease, stage 3a",                                    "CC"),
    "N18.32": ("Chronic kidney disease, stage 3b",                                    "CC"),
    "N18.4":  ("Chronic kidney disease, stage 4 (severe)",                            "CC"),
    "I48.0":  ("Paroxysmal atrial fibrillation",                                      "CC"),
    "I48.19": ("Other persistent atrial fibrillation",                                "CC"),
    "I48.20": ("Chronic atrial fibrillation, unspecified",                            "CC"),
    "D64.9":  ("Anemia, unspecified",                                                 "CC"),
    "E66.9":  ("Obesity, unspecified",                                                "CC"),
    "E78.5":  ("Hyperlipidemia, unspecified",                                         "CC"),
    "K21.0":  ("Gastro-esophageal reflux disease with esophagitis",                  "CC"),
    "E03.9":  ("Hypothyroidism, unspecified",                                         "CC"),
    "N40.1":  ("Benign prostatic hyperplasia with lower urinary tract symptoms",      "CC"),
    "I25.10": ("Atherosclerotic heart disease of native coronary artery w/o angina",  "CC"),
    "I73.9":  ("Peripheral vascular disease, unspecified",                            "CC"),
    "I82.401":("Acute DVT of unspecified deep vein of right lower extremity",         "CC"),
    "E43":    ("Unspecified severe protein-calorie malnutrition",                     "CC"),
    "F10.20": ("Alcohol dependence, uncomplicated",                                   "CC"),
    "J18.9":  ("Pneumonia, unspecified organism",                                     "CC"),
    "J15.9":  ("Unspecified bacterial pneumonia",                                     "CC"),
    "N17.9":  ("Acute kidney failure, unspecified",                                   "CC"),
    "R65.20": ("Severe sepsis without septic shock",                                  "CC"),
    "I50.22": ("Chronic systolic congestive heart failure",                           "CC"),
    "I50.30": ("Unspecified diastolic congestive heart failure",                      "CC"),
    "L03.115":("Cellulitis of right lower limb",                                      "CC"),
    "L03.116":("Cellulitis of left lower limb",                                       "CC"),
    "M17.11": ("Unilateral primary osteoarthritis, right knee",                       "CC"),
    "M17.12": ("Unilateral primary osteoarthritis, left knee",                        "CC"),
}

# ─────────────────────────────────────────────────────────────────────────────
# 4.  OPTIONAL: CMS ICD-10-CM Tabular XML PARSER
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Icd10Entry:
    code: str
    desc: str
    excludes1: List[str] = field(default_factory=list)
    excludes2: List[str] = field(default_factory=list)
    code_first: List[str] = field(default_factory=list)
    use_additional: List[str] = field(default_factory=list)


def _parse_diag_node(node: ET.Element, entries: Dict[str, Icd10Entry]) -> None:
    """Recursively parse a <diag> element from the CMS ICD-10-CM XML."""
    code_el = node.find("name")
    desc_el = node.find("desc")
    if code_el is None or desc_el is None:
        return

    code = (code_el.text or "").strip()
    desc = (desc_el.text or "").strip()
    entry = Icd10Entry(code=code, desc=desc)

    for ex1 in node.findall("excludes1/note"):
        entry.excludes1.append((ex1.text or "").strip())
    for ex2 in node.findall("excludes2/note"):
        entry.excludes2.append((ex2.text or "").strip())
    for cf in node.findall("codeFirst/note"):
        entry.code_first.append((cf.text or "").strip())
    for ua in node.findall("useAdditionalCode/note"):
        entry.use_additional.append((ua.text or "").strip())

    entries[code] = entry

    for child in node.findall("diag"):
        _parse_diag_node(child, entries)


def parse_icd10_xml(xml_path: str) -> Dict[str, Icd10Entry]:
    """
    Parse the CMS ICD-10-CM Tabular XML file.
    Returns a dict of { code: Icd10Entry }.
    Only keeps codes that start with prefixes relevant to our target DRGs.
    """
    RELEVANT_PREFIXES = (
        "I50", "R57", "A40", "A41", "R65",
        "N10", "N11", "N12", "N13", "N17", "N18", "N19", "N30", "N39", "Z99",
        "L02", "L03",
        "F20", "F25", "F31", "F32", "F33", "F06",
        "K25", "K26", "K27", "K28", "K57", "K92", "K22", "I85", "K21", "K20", "K29", "K52", "K30", "K31",
        "Z96", "M16", "M17",
    )
    entries: Dict[str, Icd10Entry] = {}
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        for diag in root.iter("diag"):
            code_el = diag.find("name")
            if code_el is not None and (code_el.text or "").startswith(RELEVANT_PREFIXES):
                _parse_diag_node(diag, entries)
    except ET.ParseError as exc:
        print(f"[WARN] XML parse error: {exc}", file=sys.stderr)
    return entries


def _extract_code_from_note(note: str) -> Optional[str]:
    """Pull the first ICD-10 code pattern from a note string like 'J18.9 pneumonia'."""
    import re
    m = re.search(r'\b([A-Z][0-9]{2}(?:\.[0-9A-Z]+)?)\b', note)
    return m.group(1) if m else None


def augment_from_xml(
    xml_entries: Dict[str, Icd10Entry],
    ex1_list: List[Tuple[str, str, str]],
    ex2_list: List[Tuple[str, str, str]],
    cf_list: List[Tuple[str, str, str]],
) -> None:
    """Add extra Excludes1/2 and Code-first pairs gleaned from the CMS XML."""
    existing_ex1 = {(a, b) for a, b, _ in ex1_list} | {(b, a) for a, b, _ in ex1_list}
    existing_ex2 = {(a, b) for a, b, _ in ex2_list} | {(b, a) for a, b, _ in ex2_list}

    for code, entry in xml_entries.items():
        for note in entry.excludes1:
            other = _extract_code_from_note(note)
            if other and (code, other) not in existing_ex1:
                ex1_list.append((code, other, f"XML Excludes1: {note}"))
                existing_ex1.add((code, other))
                existing_ex1.add((other, code))
        for note in entry.excludes2:
            other = _extract_code_from_note(note)
            if other and (code, other) not in existing_ex2:
                ex2_list.append((code, other, f"XML Excludes2: {note}"))
                existing_ex2.add((code, other))
                existing_ex2.add((other, code))
        for note in entry.code_first:
            primary = _extract_code_from_note(note)
            if primary:
                cf_list.append((code, primary, f"XML CodeFirst: {note}"))

    print(f"[XML] Augmented: {len(ex1_list)} excludes1, "
          f"{len(ex2_list)} excludes2, {len(cf_list)} code-first pairs")

# ─────────────────────────────────────────────────────────────────────────────
# 5.  PROLOG / DATALOG GENERATOR
# ─────────────────────────────────────────────────────────────────────────────

def _pl(code: str) -> str:
    """Format an ICD-10 code as a Prolog atom (single-quoted)."""
    return f"'{code}'"


def build_prolog(
    ex1: List[Tuple[str, str, str]],
    ex2: List[Tuple[str, str, str]],
    cf: List[Tuple[str, str, str]],
    sec_sev: Dict[str, Tuple[str, str]],
) -> str:
    today = date.today().isoformat()
    lines: List[str] = []

    lines += [
        "% ================================================================",
        "% GAVEL — ICD-10-CM Datalog Rules",
        f"% Generated: {today}",
        "% Source: compile_icd10_to_datalog.py (embedded KB + optional CMS XML)",
        "% Target DRGs: " + ", ".join(str(d) for d in sorted(TARGET_DRGS)),
        "% MS-DRG v42 CC/MCC designations",
        "% ================================================================",
        "",
        "% ───────────────────────────────────────────────────────────────",
        "% SCHEMA (for documentation — Prolog does not enforce types)",
        "% ───────────────────────────────────────────────────────────────",
        "% primary_dx(Code)         — patient's principal ICD-10-CM code",
        "% secondary_dx(Code)       — additional diagnosis code",
        "% procedure(Code)          — ICD-10-PCS procedure code",
        "% is_mcc(Code)             — code is an MCC when secondary",
        "% is_cc(Code)              — code is a CC when secondary",
        "% has_mcc                  — derived: any secondary is_mcc",
        "% has_cc                   — derived: any secondary is_cc",
        "% excludes1(C1,C2)         — C1 and C2 CANNOT be coded together",
        "% excludes2(C1,C2)         — C1 and C2 MAY co-exist; code both if present",
        "% code_first(Child,Parent) — Parent must precede Child in sequence",
        "% drg_valid(DRG)           — top-level DRG assignment rule",
        "",
    ]

    # ── Derived rules ─────────────────────────────────────────────────────
    lines += [
        "% ───────────────────────────────────────────────────────────────",
        "% DERIVED SEVERITY PREDICATES",
        "% ───────────────────────────────────────────────────────────────",
        "has_mcc :- secondary_dx(S), is_mcc(S).",
        "has_cc  :- secondary_dx(S), is_cc(S).",
        "",
        "% coding_valid/2 — true when two codes are not in an Excludes1 relationship",
        "coding_valid(C1, C2) :- \\+ excludes1(C1, C2), \\+ excludes1(C2, C1).",
        "",
        "% severity/1 — unified severity query",
        "severity('MCC') :- has_mcc.",
        "severity('CC')  :- has_cc, \\+ has_mcc.",
        "severity('NONE'):- \\+ has_mcc, \\+ has_cc.",
        "",
    ]

    # ── DRG validity rules ────────────────────────────────────────────────
    lines += [
        "% ───────────────────────────────────────────────────────────────",
        "% DRG VALIDITY RULES",
        "% drg_valid(DRG) holds when the case meets the criteria for DRG.",
        "% ───────────────────────────────────────────────────────────────",
        "",
    ]
    # Group templates (DRG → Prolog body)
    DRG_RULES = {
        291: [
            "% DRG 291: Heart Failure & Shock — WITH MCC",
            "drg_valid(291) :-",
            "    primary_dx(D), heart_failure_code(D),",
            "    has_mcc.",
        ],
        292: [
            "% DRG 292: Heart Failure & Shock — WITH CC, no MCC",
            "drg_valid(292) :-",
            "    primary_dx(D), heart_failure_code(D),",
            "    has_cc, \\+ has_mcc.",
        ],
        378: [
            "% DRG 378: GI Hemorrhage — WITH CC (no MCC)",
            "drg_valid(378) :-",
            "    primary_dx(D), gi_hemorrhage_code(D),",
            "    has_cc, \\+ has_mcc.",
        ],
        392: [
            "% DRG 392: Esophagitis/Gastroenteritis/Digestive Disorders — w/o MCC",
            "drg_valid(392) :-",
            "    primary_dx(D), digestive_code(D),",
            "    \\+ has_mcc.",
        ],
        470: [
            "% DRG 470: Major Joint Replacement — WITHOUT MCC",
            "drg_valid(470) :-",
            "    primary_dx(D), joint_replacement_code(D),",
            "    \\+ has_mcc.",
        ],
        603: [
            "% DRG 603: Cellulitis — WITHOUT MCC",
            "drg_valid(603) :-",
            "    primary_dx(D), cellulitis_code(D),",
            "    \\+ has_mcc.",
        ],
        683: [
            "% DRG 683: Renal Failure — WITH CC, no MCC",
            "drg_valid(683) :-",
            "    primary_dx(D), renal_failure_code(D),",
            "    has_cc, \\+ has_mcc.",
        ],
        690: [
            "% DRG 690: Kidney & UTI — WITHOUT MCC",
            "drg_valid(690) :-",
            "    primary_dx(D), kidney_uti_code(D),",
            "    \\+ has_mcc.",
        ],
        871: [
            "% DRG 871: Septicemia/Severe Sepsis — no MV >96hr, WITH MCC",
            "drg_valid(871) :-",
            "    primary_dx(D), sepsis_code(D),",
            "    has_mcc,",
            "    \\+ mechanical_ventilation_96hr.",
        ],
        872: [
            "% DRG 872: Septicemia/Severe Sepsis — no MV >96hr, WITHOUT MCC",
            "drg_valid(872) :-",
            "    primary_dx(D), sepsis_code(D),",
            "    \\+ has_mcc,",
            "    \\+ mechanical_ventilation_96hr.",
        ],
        885: [
            "% DRG 885: Psychoses — severity-neutral",
            "drg_valid(885) :-",
            "    primary_dx(D), psychoses_code(D).",
        ],
    }
    for drg in sorted(TARGET_DRGS):
        if drg in DRG_RULES:
            lines += DRG_RULES[drg]
            lines.append("")

    # ── Code-group membership facts ───────────────────────────────────────
    GROUP_PRED = {
        "heart_failure":    "heart_failure_code",
        "sepsis":           "sepsis_code",
        "gi_hemorrhage":    "gi_hemorrhage_code",
        "digestive":        "digestive_code",
        "joint_replacement":"joint_replacement_code",
        "cellulitis":       "cellulitis_code",
        "kidney_uti":       "kidney_uti_code",
        "renal_failure":    "renal_failure_code",
        "psychoses":        "psychoses_code",
    }
    lines += [
        "% ───────────────────────────────────────────────────────────────",
        "% CODE GROUP MEMBERSHIP FACTS",
        "% ───────────────────────────────────────────────────────────────",
        "",
    ]
    for group, pred in GROUP_PRED.items():
        codes = ICD10_BY_GROUP.get(group, {})
        if not codes:
            continue
        lines.append(f"% {group.replace('_', ' ').title()} ({len(codes)} codes)")
        for code, (desc, _, _) in sorted(codes.items()):
            lines.append(f"{pred}({_pl(code)}).  % {desc}")
        lines.append("")

    # ── MCC / CC severity facts ────────────────────────────────────────────
    mcc_codes = {c: d for c, (d, sev) in sec_sev.items() if sev == "MCC"}
    cc_codes  = {c: d for c, (d, sev) in sec_sev.items() if sev == "CC"}

    # Also include primary codes flagged as MCC/CC in the group definitions
    for group, codes in ICD10_BY_GROUP.items():
        for code, (desc, is_mcc, is_cc) in codes.items():
            if is_mcc:
                mcc_codes.setdefault(code, desc)
            if is_cc:
                cc_codes.setdefault(code, desc)

    lines += [
        "% ───────────────────────────────────────────────────────────────",
        f"% SEVERITY FACTS  (MS-DRG v42 CC/MCC — {len(mcc_codes)} MCC, {len(cc_codes)} CC)",
        "% ───────────────────────────────────────────────────────────────",
        "",
        f"% ── MCCs ({len(mcc_codes)}) ──",
    ]
    for code in sorted(mcc_codes):
        lines.append(f"is_mcc({_pl(code)}).  % {mcc_codes[code]}")
    lines.append("")
    lines.append(f"% ── CCs ({len(cc_codes)}) ──")
    for code in sorted(cc_codes):
        lines.append(f"is_cc({_pl(code)}).  % {cc_codes[code]}")
    lines.append("")

    # ── Excludes1 ────────────────────────────────────────────────────────
    lines += [
        "% ───────────────────────────────────────────────────────────────",
        f"% EXCLUDES1 — codes that can NEVER be coded simultaneously ({len(ex1)})",
        "% ───────────────────────────────────────────────────────────────",
        "",
    ]
    for a, b, reason in ex1:
        lines.append(f"excludes1({_pl(a)}, {_pl(b)}).  % {reason}")
    lines.append("")

    # ── Excludes2 ────────────────────────────────────────────────────────
    lines += [
        "% ───────────────────────────────────────────────────────────────",
        f"% EXCLUDES2 — codes that may co-exist; code both when clinically present ({len(ex2)})",
        "% ───────────────────────────────────────────────────────────────",
        "",
    ]
    for a, b, reason in ex2:
        lines.append(f"excludes2({_pl(a)}, {_pl(b)}).  % {reason}")
    lines.append("")

    # ── Code-first ────────────────────────────────────────────────────────
    lines += [
        "% ───────────────────────────────────────────────────────────────",
        f"% CODE-FIRST DIRECTIVES — sequencing constraints ({len(cf)})",
        "% code_first(Manifestation, RequiredPrimary)",
        "% ───────────────────────────────────────────────────────────────",
        "",
    ]
    for child_, parent, reason in cf:
        lines.append(f"code_first({_pl(child_)}, {_pl(parent)}).  % {reason}")
    lines.append("")

    lines += [
        "% ── END OF GAVEL DATALOG RULES ──",
    ]
    return "\n".join(lines) + "\n"


# ─────────────────────────────────────────────────────────────────────────────
# 6.  JSON SUPPLEMENT GENERATOR  (extends drg_rules.json)
# ─────────────────────────────────────────────────────────────────────────────

def build_json_supplement(
    ex1: List[Tuple[str, str, str]],
    ex2: List[Tuple[str, str, str]],
    cf: List[Tuple[str, str, str]],
    sec_sev: Dict[str, Tuple[str, str]],
) -> dict:
    today = date.today().isoformat()

    mcc_list = [{"code": c, "desc": d} for c, (d, sev) in sorted(sec_sev.items()) if sev == "MCC"]
    cc_list  = [{"code": c, "desc": d} for c, (d, sev) in sorted(sec_sev.items()) if sev == "CC"]

    ex1_list = [{"code_a": a, "code_b": b, "rationale": r} for a, b, r in ex1]
    ex2_list = [{"code_a": a, "code_b": b, "rationale": r} for a, b, r in ex2]
    cf_list  = [{"manifestation": ch, "required_primary": pr, "rationale": r} for ch, pr, r in cf]

    icd10_groups: dict = {}
    for group, codes in ICD10_BY_GROUP.items():
        icd10_groups[group] = {
            code: {"desc": d, "primary_mcc": mcc, "primary_cc": cc}
            for code, (d, mcc, cc) in sorted(codes.items())
        }

    return {
        "_comment": (
            "ICD-10-CM supplement for drg_rules.json. "
            "Auto-generated by compile_icd10_to_datalog.py. "
            f"Date: {today}."
        ),
        "source": {
            "icd10_version": "ICD-10-CM 2025",
            "msdrg_version": "MS-DRG v42",
            "generated": today,
            "target_drgs": sorted(TARGET_DRGS),
        },
        "icd10_code_groups": icd10_groups,
        "severity_classification_icd10": {
            "MCC": [{"code": c, "desc": d} for c, (d, sev) in sorted(sec_sev.items()) if sev == "MCC"],
            "CC":  [{"code": c, "desc": d} for c, (d, sev) in sorted(sec_sev.items()) if sev == "CC"],
        },
        "excludes1_pairs": ex1_list,
        "excludes2_pairs": ex2_list,
        "code_first_directives": cf_list,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 7.  BEAMER SLIDE GENERATOR  (follows slides.tex format/colour scheme)
# ─────────────────────────────────────────────────────────────────────────────

_SAMPLE_PL = r"""
drg_valid(871) :-
    primary_dx(D), sepsis_code(D),
    has_mcc,
    \+ mechanical_ventilation_96hr.

has_mcc :- secondary_dx(S), is_mcc(S).

is_mcc('R65.21').  % Severe sepsis w/ shock
is_mcc('A41.02').  % Sepsis due to MRSA
excludes1('R65.20','R65.21').
code_first('R65.21','A41.9').
""".strip()

_SAMPLE_PL2 = r"""
drg_valid(291) :-
    primary_dx(D), heart_failure_code(D),
    has_mcc.

drg_valid(292) :-
    primary_dx(D), heart_failure_code(D),
    has_cc, \+ has_mcc.

excludes1('I50.1','I50.20').
excludes2('I50.9','I11.0').
""".strip()


def build_beamer_slide() -> str:
    today = date.today().strftime("%B %Y")
    n_ex1 = len(EXCLUDES1)
    n_ex2 = len(EXCLUDES2)
    n_cf  = len(CODE_FIRST)
    n_mcc = sum(1 for _, sev in SECONDARY_SEVERITY.values() if sev == "MCC")
    n_cc  = sum(1 for _, sev in SECONDARY_SEVERITY.values() if sev == "CC")
    total_codes = sum(len(g) for g in ICD10_BY_GROUP.values())

    sample_pl  = _SAMPLE_PL.replace("\\", "\\\\")   # escape backslashes for lstlisting
    sample_pl2 = _SAMPLE_PL2.replace("\\", "\\\\")

    tex = r"""\% ══════════ ICD-10 DATALOG SLIDE (insert into slides.tex) ════════════
\% Add the Prolog lstdefinestyle block to your preamble first (see below)

\% ── PREAMBLE ADDITION ───────────────────────────────────────────────────────
\% Paste this after the existing \lstdefinestyle{json}{...} block:
\%
\% \lstdefinestyle{pl}{
\%   language=Prolog,
\%   basicstyle=\ttfamily\fontsize{6.5}{8}\selectfont,
\%   keywordstyle=\color{kw}\bfseries,
\%   commentstyle=\color{cmt}\itshape,
\%   stringstyle=\color{str},
\%   backgroundcolor=\color{codebg},
\%   frame=single, framerule=0.3pt, rulecolor=\color{dkblue!30},
\%   xleftmargin=4pt, xrightmargin=4pt,
\%   aboveskip=4pt, belowskip=2pt,
\%   breaklines=true, showstringspaces=false,
\%   morekeywords={drg_valid,has_mcc,has_cc,is_mcc,is_cc,
\%                 excludes1,excludes2,code_first,
\%                 primary_dx,secondary_dx,sepsis_code,
\%                 heart_failure_code,coding_valid,severity},
\% }

""".lstrip("%").replace(r"\%", "%")

    # Build the actual LaTeX frame
    tex += r"""\begin{frame}{M3 Source: ICD-10-CM Datalog Rules (""" + today + r""")}
  \small
  \textbf{compile\_icd10\_to\_datalog.py} compiles CMS ICD-10-CM knowledge into
  Prolog facts loaded by the M3 rule engine at runtime.

  \vspace{0.2cm}
  \begin{columns}[T]
    \begin{column}{0.47\textwidth}
      \textbf{Sepsis (DRG 871/872)}
      \lstset{style=pl}
      \begin{lstlisting}
""" + _SAMPLE_PL + r"""
      \end{lstlisting}
    \end{column}
    \hfill
    \begin{column}{0.47\textwidth}
      \textbf{Heart Failure (DRG 291/292)}
      \lstset{style=pl}
      \begin{lstlisting}
""" + _SAMPLE_PL2 + r"""
      \end{lstlisting}
    \end{column}
  \end{columns}

  \vspace{0.25cm}
  \centering\footnotesize
  \begin{tabular}{@{}lrr@{}}
    \toprule
    \textbf{Rule Type} & \textbf{Count} & \textbf{Source} \\
    \midrule
    \rowcolor{hlgreen!40} ICD-10-CM codes (9 groups)  & """ + str(total_codes) + r""" & Embedded KB \\
    \rowcolor{hlyellow}   MCC designations             & """ + str(n_mcc) + r""" & MS-DRG v42  \\
    \rowcolor{hlyellow}   CC designations              & """ + str(n_cc) + r""" & MS-DRG v42  \\
    \rowcolor{hlpink}     Excludes1 pairs              & """ + str(n_ex1) + r""" & ICD-10-CM 2025 \\
    \rowcolor{hlorange!40}Excludes2 pairs              & """ + str(n_ex2) + r""" & ICD-10-CM 2025 \\
    \rowcolor{hlorange!40}Code-first directives        & """ + str(n_cf) + r""" & ICD-10-CM 2025 \\
    \bottomrule
  \end{tabular}

  \vspace{0.15cm}
  \raggedright
  {\scriptsize
    \textcolor{dkgreen}{Green} = code group facts\quad
    \textcolor{dkblue}{Yellow} = severity markers\quad
    \textcolor{dkred}{Pink} = hard exclusions\quad
    \textcolor{str}{Orange} = soft constraints / sequencing}
\end{frame}
"""
    return tex


# ─────────────────────────────────────────────────────────────────────────────
# 8.  MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compile ICD-10-CM coding rules into GAVEL Datalog format"
    )
    parser.add_argument(
        "--xml",
        metavar="PATH",
        help="Path to CMS ICD-10-CM Tabular XML file (optional; augments embedded KB)",
    )
    parser.add_argument(
        "--out-dir",
        metavar="DIR",
        default=os.path.join(os.path.dirname(__file__), "data"),
        help="Output directory for drg_rules.pl and icd10_supplement.json "
             "(default: gavel/data/)",
    )
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # --- Work on mutable copies so XML augmentation doesn't clobber the module-level lists ---
    ex1 = list(EXCLUDES1)
    ex2 = list(EXCLUDES2)
    cf  = list(CODE_FIRST)
    sec = dict(SECONDARY_SEVERITY)

    # --- Optional XML augmentation ---
    if args.xml:
        if not os.path.isfile(args.xml):
            print(f"[ERROR] XML file not found: {args.xml}", file=sys.stderr)
            sys.exit(1)
        print(f"[INFO] Parsing ICD-10-CM XML: {args.xml}")
        xml_entries = parse_icd10_xml(args.xml)
        print(f"[INFO] Parsed {len(xml_entries)} relevant entries from XML")
        augment_from_xml(xml_entries, ex1, ex2, cf)
    else:
        print("[INFO] No XML supplied — using embedded ICD-10-CM KB only")

    # --- Generate Prolog ---
    pl_path = os.path.join(args.out_dir, "drg_rules.pl")
    pl_text = build_prolog(ex1, ex2, cf, sec)
    with open(pl_path, "w", encoding="utf-8") as fh:
        fh.write(pl_text)
    print(f"[OK]   Prolog rules  → {pl_path}")
    print(f"       {pl_text.count(chr(10))} lines, "
          f"{sum(1 for l in pl_text.splitlines() if l and not l.startswith('%'))} facts/rules")

    # --- Generate JSON supplement ---
    json_path = os.path.join(args.out_dir, "icd10_supplement.json")
    supplement = build_json_supplement(ex1, ex2, cf, sec)
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(supplement, fh, indent=2)
    print(f"[OK]   JSON supplement → {json_path}")

    # --- Generate Beamer slide ---
    slide_path = os.path.join(os.path.dirname(args.out_dir), "datalog_slide.tex")
    slide_text = build_beamer_slide()
    with open(slide_path, "w", encoding="utf-8") as fh:
        fh.write(slide_text)
    print(f"[OK]   Beamer slide   → {slide_path}")

    # --- Summary ---
    total_codes = sum(len(g) for g in ICD10_BY_GROUP.values())
    n_mcc = sum(1 for _, sev in sec.values() if sev == "MCC")
    n_cc  = sum(1 for _, sev in sec.values() if sev == "CC")
    print()
    print("── Compilation summary ──────────────────────────────")
    print(f"  ICD-10-CM codes compiled : {total_codes:>4}  (9 clinical groups)")
    print(f"  MCC designations         : {n_mcc:>4}  (MS-DRG v42)")
    print(f"  CC  designations         : {n_cc:>4}  (MS-DRG v42)")
    print(f"  Excludes1 pairs          : {len(ex1):>4}")
    print(f"  Excludes2 pairs          : {len(ex2):>4}")
    print(f"  Code-first directives    : {len(cf):>4}")
    print(f"  Target DRGs covered      : {len(TARGET_DRGS):>4}  "
          f"({', '.join(str(d) for d in sorted(TARGET_DRGS))})")
    print("─────────────────────────────────────────────────────")


if __name__ == "__main__":
    main()
