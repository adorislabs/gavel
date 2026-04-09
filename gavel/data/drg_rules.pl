% ================================================================
% GAVEL — ICD-10-CM Datalog Rules
% Generated: 2026-04-07
% Source: compile_icd10_to_datalog.py (embedded KB + optional CMS XML)
% Target DRGs: 291, 292, 378, 392, 470, 603, 683, 690, 871, 872, 885
% MS-DRG v42 CC/MCC designations
% ================================================================

% ───────────────────────────────────────────────────────────────
% SCHEMA (for documentation — Prolog does not enforce types)
% ───────────────────────────────────────────────────────────────
% primary_dx(Code)         — patient's principal ICD-10-CM code
% secondary_dx(Code)       — additional diagnosis code
% procedure(Code)          — ICD-10-PCS procedure code
% is_mcc(Code)             — code is an MCC when secondary
% is_cc(Code)              — code is a CC when secondary
% has_mcc                  — derived: any secondary is_mcc
% has_cc                   — derived: any secondary is_cc
% excludes1(C1,C2)         — C1 and C2 CANNOT be coded together
% excludes2(C1,C2)         — C1 and C2 MAY co-exist; code both if present
% code_first(Child,Parent) — Parent must precede Child in sequence
% drg_valid(DRG)           — top-level DRG assignment rule

% ───────────────────────────────────────────────────────────────
% DERIVED SEVERITY PREDICATES
% ───────────────────────────────────────────────────────────────
has_mcc :- secondary_dx(S), is_mcc(S).
has_cc  :- secondary_dx(S), is_cc(S).

% coding_valid/2 — true when two codes are not in an Excludes1 relationship
coding_valid(C1, C2) :- \+ excludes1(C1, C2), \+ excludes1(C2, C1).

% severity/1 — unified severity query
severity('MCC') :- has_mcc.
severity('CC')  :- has_cc, \+ has_mcc.
severity('NONE'):- \+ has_mcc, \+ has_cc.

% ───────────────────────────────────────────────────────────────
% DRG VALIDITY RULES
% drg_valid(DRG) holds when the case meets the criteria for DRG.
% ───────────────────────────────────────────────────────────────

% DRG 291: Heart Failure & Shock — WITH MCC
drg_valid(291) :-
    primary_dx(D), heart_failure_code(D),
    has_mcc.

% DRG 292: Heart Failure & Shock — WITH CC, no MCC
drg_valid(292) :-
    primary_dx(D), heart_failure_code(D),
    has_cc, \+ has_mcc.

% DRG 378: GI Hemorrhage — WITH CC (no MCC)
drg_valid(378) :-
    primary_dx(D), gi_hemorrhage_code(D),
    has_cc, \+ has_mcc.

% DRG 392: Esophagitis/Gastroenteritis/Digestive Disorders — w/o MCC
drg_valid(392) :-
    primary_dx(D), digestive_code(D),
    \+ has_mcc.

% DRG 470: Major Joint Replacement — WITHOUT MCC
drg_valid(470) :-
    primary_dx(D), joint_replacement_code(D),
    \+ has_mcc.

% DRG 603: Cellulitis — WITHOUT MCC
drg_valid(603) :-
    primary_dx(D), cellulitis_code(D),
    \+ has_mcc.

% DRG 683: Renal Failure — WITH CC, no MCC
drg_valid(683) :-
    primary_dx(D), renal_failure_code(D),
    has_cc, \+ has_mcc.

% DRG 690: Kidney & UTI — WITHOUT MCC
drg_valid(690) :-
    primary_dx(D), kidney_uti_code(D),
    \+ has_mcc.

% DRG 871: Septicemia/Severe Sepsis — no MV >96hr, WITH MCC
drg_valid(871) :-
    primary_dx(D), sepsis_code(D),
    has_mcc,
    \+ mechanical_ventilation_96hr.

% DRG 872: Septicemia/Severe Sepsis — no MV >96hr, WITHOUT MCC
drg_valid(872) :-
    primary_dx(D), sepsis_code(D),
    \+ has_mcc,
    \+ mechanical_ventilation_96hr.

% DRG 885: Psychoses — severity-neutral
drg_valid(885) :-
    primary_dx(D), psychoses_code(D).

% ───────────────────────────────────────────────────────────────
% CODE GROUP MEMBERSHIP FACTS
% ───────────────────────────────────────────────────────────────

% Heart Failure (26 codes)
heart_failure_code('I50.1').  % Left ventricular failure, unspecified
heart_failure_code('I50.20').  % Unspecified systolic (congestive) heart failure
heart_failure_code('I50.21').  % Acute systolic (congestive) heart failure
heart_failure_code('I50.22').  % Chronic systolic (congestive) heart failure
heart_failure_code('I50.23').  % Acute on chronic systolic (congestive) heart failure
heart_failure_code('I50.30').  % Unspecified diastolic (congestive) heart failure
heart_failure_code('I50.31').  % Acute diastolic (congestive) heart failure
heart_failure_code('I50.32').  % Chronic diastolic (congestive) heart failure
heart_failure_code('I50.33').  % Acute on chronic diastolic (congestive) heart failure
heart_failure_code('I50.40').  % Combined systolic & diastolic HF, unspecified
heart_failure_code('I50.41').  % Acute combined systolic & diastolic HF
heart_failure_code('I50.42').  % Chronic combined systolic & diastolic HF
heart_failure_code('I50.43').  % Acute on chronic combined systolic & diastolic HF
heart_failure_code('I50.810').  % Right heart failure, unspecified
heart_failure_code('I50.811').  % Acute right heart failure
heart_failure_code('I50.812').  % Chronic right heart failure
heart_failure_code('I50.813').  % Acute on chronic right heart failure
heart_failure_code('I50.814').  % Right heart failure due to left heart failure
heart_failure_code('I50.82').  % Biventricular heart failure
heart_failure_code('I50.83').  % High output heart failure
heart_failure_code('I50.84').  % End stage heart failure
heart_failure_code('I50.89').  % Other heart failure
heart_failure_code('I50.9').  % Heart failure, unspecified
heart_failure_code('R57.0').  % Cardiogenic shock
heart_failure_code('R57.1').  % Hypovolemic shock
heart_failure_code('R57.9').  % Shock, unspecified

% Sepsis (22 codes)
sepsis_code('A40.0').  % Sepsis due to streptococcus, group A
sepsis_code('A40.1').  % Sepsis due to streptococcus, group B
sepsis_code('A40.3').  % Sepsis due to Streptococcus pneumoniae
sepsis_code('A40.8').  % Other streptococcal sepsis
sepsis_code('A40.9').  % Streptococcal sepsis, unspecified
sepsis_code('A41.01').  % Sepsis due to Methicillin susceptible Staphylococcus aureus
sepsis_code('A41.02').  % Sepsis due to Methicillin resistant Staphylococcus aureus
sepsis_code('A41.1').  % Sepsis due to other specified Staphylococcus
sepsis_code('A41.2').  % Sepsis due to unspecified Staphylococcus
sepsis_code('A41.3').  % Sepsis due to Hemophilus influenzae
sepsis_code('A41.4').  % Sepsis due to anaerobes
sepsis_code('A41.50').  % Gram-negative sepsis, unspecified
sepsis_code('A41.51').  % Sepsis due to Escherichia coli
sepsis_code('A41.52').  % Sepsis due to Pseudomonas
sepsis_code('A41.53').  % Sepsis due to Serratia
sepsis_code('A41.54').  % Sepsis due to Acinetobacter baumannii
sepsis_code('A41.59').  % Other Gram-negative sepsis
sepsis_code('A41.81').  % Sepsis due to Enterococcus
sepsis_code('A41.89').  % Other specified sepsis
sepsis_code('A41.9').  % Sepsis, unspecified organism
sepsis_code('R65.20').  % Severe sepsis without septic shock
sepsis_code('R65.21').  % Severe sepsis with septic shock

% Gi Hemorrhage (15 codes)
gi_hemorrhage_code('I85.01').  % Esophageal varices with bleeding
gi_hemorrhage_code('K22.11').  % Ulcer of esophagus with bleeding
gi_hemorrhage_code('K25.0').  % Gastric ulcer, acute with hemorrhage
gi_hemorrhage_code('K25.2').  % Gastric ulcer, acute with both hemorrhage and perforation
gi_hemorrhage_code('K25.4').  % Gastric ulcer, chronic with hemorrhage
gi_hemorrhage_code('K26.0').  % Duodenal ulcer, acute with hemorrhage
gi_hemorrhage_code('K26.4').  % Duodenal ulcer, chronic with hemorrhage
gi_hemorrhage_code('K27.0').  % Peptic ulcer, unspecified, acute with hemorrhage
gi_hemorrhage_code('K28.0').  % Gastrojejunal ulcer, acute with hemorrhage
gi_hemorrhage_code('K57.01').  % Diverticulosis of sm intestine with perforation/abscess and bleeding
gi_hemorrhage_code('K57.11').  % Diverticulosis of large intestine with bleeding
gi_hemorrhage_code('K57.31').  % Diverticulosis of large intestine with bleeding NOS
gi_hemorrhage_code('K92.0').  % Hematemesis
gi_hemorrhage_code('K92.1').  % Melena
gi_hemorrhage_code('K92.2').  % Gastrointestinal hemorrhage, unspecified

% Digestive (10 codes)
digestive_code('K20.0').  % Eosinophilic esophagitis
digestive_code('K20.9').  % Esophagitis, unspecified
digestive_code('K21.0').  % Gastro-esophageal reflux disease with esophagitis
digestive_code('K21.9').  % Gastro-esophageal reflux disease without esophagitis
digestive_code('K29.00').  % Acute gastritis without bleeding
digestive_code('K29.01').  % Acute gastritis with bleeding
digestive_code('K29.70').  % Gastritis, unspecified, without bleeding
digestive_code('K30').  % Functional dyspepsia
digestive_code('K31.84').  % Gastroparesis
digestive_code('K52.9').  % Noninfective gastroenteritis and colitis, unspecified

% Joint Replacement (14 codes)
joint_replacement_code('M16.11').  % Unilateral primary osteoarthritis, right hip
joint_replacement_code('M16.12').  % Unilateral primary osteoarthritis, left hip
joint_replacement_code('M16.51').  % Unilateral post-traumatic osteoarthritis, right hip
joint_replacement_code('M16.52').  % Unilateral post-traumatic osteoarthritis, left hip
joint_replacement_code('M17.11').  % Unilateral primary osteoarthritis, right knee
joint_replacement_code('M17.12').  % Unilateral primary osteoarthritis, left knee
joint_replacement_code('M17.31').  % Unilateral post-traumatic osteoarthritis, right knee
joint_replacement_code('M17.32').  % Unilateral post-traumatic osteoarthritis, left knee
joint_replacement_code('Z96.641').  % Presence of right artificial hip joint
joint_replacement_code('Z96.642').  % Presence of left artificial hip joint
joint_replacement_code('Z96.649').  % Presence of unspecified artificial hip joint
joint_replacement_code('Z96.651').  % Presence of right artificial knee joint
joint_replacement_code('Z96.652').  % Presence of left artificial knee joint
joint_replacement_code('Z96.659').  % Presence of unspecified artificial knee joint

% Cellulitis (21 codes)
cellulitis_code('L02.01').  % Cutaneous abscess of face
cellulitis_code('L02.211').  % Cutaneous abscess of abdominal wall
cellulitis_code('L02.31').  % Cutaneous abscess of buttock
cellulitis_code('L02.611').  % Cutaneous abscess of right foot
cellulitis_code('L02.619').  % Cutaneous abscess of foot, unspecified
cellulitis_code('L03.011').  % Cellulitis of right finger
cellulitis_code('L03.012').  % Cellulitis of left finger
cellulitis_code('L03.019').  % Cellulitis of finger, unspecified
cellulitis_code('L03.111').  % Cellulitis of right axilla
cellulitis_code('L03.112').  % Cellulitis of left axilla
cellulitis_code('L03.113').  % Cellulitis of right upper limb
cellulitis_code('L03.114').  % Cellulitis of left upper limb
cellulitis_code('L03.115').  % Cellulitis of right lower limb
cellulitis_code('L03.116').  % Cellulitis of left lower limb
cellulitis_code('L03.211').  % Cellulitis of face
cellulitis_code('L03.311').  % Cellulitis of abdominal wall
cellulitis_code('L03.313').  % Cellulitis of back [any part, except buttock]
cellulitis_code('L03.317').  % Cellulitis of buttock
cellulitis_code('L03.319').  % Cellulitis of trunk, unspecified
cellulitis_code('L03.90').  % Cellulitis, unspecified
cellulitis_code('L03.91').  % Acute lymphangitis, unspecified

% Kidney Uti (14 codes)
kidney_uti_code('N10').  % Acute pyelonephritis
kidney_uti_code('N11.0').  % Nonobstructive reflux-associated chronic pyelonephritis
kidney_uti_code('N11.1').  % Chronic obstructive pyelonephritis
kidney_uti_code('N11.8').  % Other chronic tubulo-interstitial nephritis
kidney_uti_code('N11.9').  % Chronic tubulo-interstitial nephritis, unspecified
kidney_uti_code('N12').  % Tubulo-interstitial nephritis, NOS
kidney_uti_code('N13.6').  % Pyonephrosis
kidney_uti_code('N30.00').  % Acute cystitis without hematuria
kidney_uti_code('N30.01').  % Acute cystitis with hematuria
kidney_uti_code('N30.10').  % Interstitial cystitis (chronic) without hematuria
kidney_uti_code('N30.40').  % Irradiation cystitis without hematuria
kidney_uti_code('N30.80').  % Other cystitis without hematuria
kidney_uti_code('N30.90').  % Cystitis, unspecified without hematuria
kidney_uti_code('N39.0').  % Urinary tract infection, site not specified

% Renal Failure (16 codes)
renal_failure_code('N17.0').  % Acute kidney failure with tubular necrosis
renal_failure_code('N17.1').  % Acute kidney failure with acute cortical necrosis
renal_failure_code('N17.2').  % Acute kidney failure with medullary necrosis
renal_failure_code('N17.8').  % Other acute kidney failure
renal_failure_code('N17.9').  % Acute kidney failure, unspecified
renal_failure_code('N18.1').  % Chronic kidney disease, stage 1
renal_failure_code('N18.2').  % Chronic kidney disease, stage 2 (mild)
renal_failure_code('N18.30').  % Chronic kidney disease, stage 3 unspecified
renal_failure_code('N18.31').  % Chronic kidney disease, stage 3a
renal_failure_code('N18.32').  % Chronic kidney disease, stage 3b
renal_failure_code('N18.4').  % Chronic kidney disease, stage 4 (severe)
renal_failure_code('N18.5').  % Chronic kidney disease, stage 5
renal_failure_code('N18.6').  % End-stage renal disease
renal_failure_code('N18.9').  % Chronic kidney disease, unspecified
renal_failure_code('N19').  % Unspecified kidney failure
renal_failure_code('Z99.2').  % Dependence on renal dialysis

% Psychoses (19 codes)
psychoses_code('F06.0').  % Psychotic disorder with hallucinations due to known physiological condition
psychoses_code('F06.2').  % Psychotic disorder with delusions due to known physiological condition
psychoses_code('F20.0').  % Paranoid schizophrenia
psychoses_code('F20.1').  % Disorganized schizophrenia
psychoses_code('F20.2').  % Catatonic schizophrenia
psychoses_code('F20.3').  % Undifferentiated schizophrenia
psychoses_code('F20.5').  % Residual schizophrenia
psychoses_code('F20.81').  % Schizophreniform disorder
psychoses_code('F20.89').  % Other schizophrenia
psychoses_code('F20.9').  % Schizophrenia, unspecified
psychoses_code('F25.0').  % Schizoaffective disorder, bipolar type
psychoses_code('F25.1').  % Schizoaffective disorder, depressive type
psychoses_code('F25.8').  % Other schizoaffective disorders
psychoses_code('F25.9').  % Schizoaffective disorder, unspecified
psychoses_code('F31.2').  % Bipolar I, current episode manic with psychotic features
psychoses_code('F31.5').  % Bipolar I, current episode depressed with psychotic features
psychoses_code('F31.64').  % Bipolar I, current episode mixed with psychotic features
psychoses_code('F32.3').  % Major depressive disorder, single episode, severe with psychosis
psychoses_code('F33.3').  % Major depressive disorder, recurrent, severe with psychosis

% ───────────────────────────────────────────────────────────────
% SEVERITY FACTS  (MS-DRG v42 CC/MCC — 43 MCC, 109 CC)
% ───────────────────────────────────────────────────────────────

% ── MCCs (43) ──
is_mcc('A40.0').  % Sepsis due to streptococcus, group A
is_mcc('A40.1').  % Sepsis due to streptococcus, group B
is_mcc('A40.3').  % Sepsis due to Streptococcus pneumoniae
is_mcc('A40.8').  % Other streptococcal sepsis
is_mcc('A40.9').  % Streptococcal sepsis, unspecified
is_mcc('A41.01').  % Sepsis due to MSSA
is_mcc('A41.02').  % Sepsis due to MRSA
is_mcc('A41.1').  % Sepsis due to other specified Staphylococcus
is_mcc('A41.2').  % Sepsis due to unspecified Staphylococcus
is_mcc('A41.3').  % Sepsis due to Hemophilus influenzae
is_mcc('A41.4').  % Sepsis due to anaerobes
is_mcc('A41.50').  % Gram-negative sepsis, unspecified
is_mcc('A41.51').  % Sepsis due to Escherichia coli
is_mcc('A41.52').  % Sepsis due to Pseudomonas
is_mcc('A41.53').  % Sepsis due to Serratia
is_mcc('A41.54').  % Sepsis due to Acinetobacter baumannii
is_mcc('A41.59').  % Other Gram-negative sepsis
is_mcc('A41.81').  % Sepsis due to Enterococcus
is_mcc('A41.89').  % Other specified sepsis
is_mcc('A41.9').  % Sepsis, unspecified organism
is_mcc('D65').  % Disseminated intravascular coagulation (DIC)
is_mcc('G93.41').  % Metabolic encephalopathy
is_mcc('I46.9').  % Cardiac arrest, cause unspecified
is_mcc('I50.84').  % End stage heart failure
is_mcc('I85.01').  % Esophageal varices with bleeding
is_mcc('J80').  % Acute respiratory distress syndrome (ARDS)
is_mcc('J96.00').  % Acute respiratory failure, unspecified whether hypoxia/hypercapnia
is_mcc('J96.01').  % Acute respiratory failure with hypoxia
is_mcc('J96.02').  % Acute respiratory failure with hypercapnia
is_mcc('K72.01').  % Acute hepatic failure with coma
is_mcc('N17.0').  % Acute kidney failure with tubular necrosis
is_mcc('N17.1').  % Acute kidney failure with acute cortical necrosis
is_mcc('N17.2').  % Acute kidney failure with medullary necrosis
is_mcc('N17.8').  % Other acute kidney failure
is_mcc('N17.9').  % Acute kidney failure, unspecified
is_mcc('N18.4').  % Chronic kidney disease, stage 4 (severe)
is_mcc('N18.5').  % Chronic kidney disease, stage 5
is_mcc('N18.6').  % End-stage renal disease
is_mcc('R57.0').  % Cardiogenic shock
is_mcc('R57.1').  % Hypovolemic shock
is_mcc('R57.9').  % Shock, unspecified
is_mcc('R65.20').  % Severe sepsis without septic shock
is_mcc('R65.21').  % Severe sepsis with septic shock

% ── CCs (109) ──
is_cc('D64.9').  % Anemia, unspecified
is_cc('E03.9').  % Hypothyroidism, unspecified
is_cc('E11.621').  % Type 2 diabetes mellitus with foot ulcer
is_cc('E11.65').  % Type 2 diabetes mellitus with hyperglycemia
is_cc('E11.9').  % Type 2 diabetes mellitus without complication
is_cc('E43').  % Unspecified severe protein-calorie malnutrition
is_cc('E66.9').  % Obesity, unspecified
is_cc('E78.5').  % Hyperlipidemia, unspecified
is_cc('F06.0').  % Psychotic disorder with hallucinations due to known physiological condition
is_cc('F06.2').  % Psychotic disorder with delusions due to known physiological condition
is_cc('F10.20').  % Alcohol dependence, uncomplicated
is_cc('F20.0').  % Paranoid schizophrenia
is_cc('F20.1').  % Disorganized schizophrenia
is_cc('F20.2').  % Catatonic schizophrenia
is_cc('F20.3').  % Undifferentiated schizophrenia
is_cc('F20.5').  % Residual schizophrenia
is_cc('F20.81').  % Schizophreniform disorder
is_cc('F20.89').  % Other schizophrenia
is_cc('F20.9').  % Schizophrenia, unspecified
is_cc('F25.0').  % Schizoaffective disorder, bipolar type
is_cc('F25.1').  % Schizoaffective disorder, depressive type
is_cc('F25.8').  % Other schizoaffective disorders
is_cc('F25.9').  % Schizoaffective disorder, unspecified
is_cc('F31.2').  % Bipolar I, current episode manic with psychotic features
is_cc('F31.5').  % Bipolar I, current episode depressed with psychotic features
is_cc('F31.64').  % Bipolar I, current episode mixed with psychotic features
is_cc('F32.3').  % Major depressive disorder, single episode, severe with psychosis
is_cc('F33.3').  % Major depressive disorder, recurrent, severe with psychosis
is_cc('I10').  % Essential (primary) hypertension
is_cc('I25.10').  % Atherosclerotic heart disease of native coronary artery w/o angina
is_cc('I48.0').  % Paroxysmal atrial fibrillation
is_cc('I48.19').  % Other persistent atrial fibrillation
is_cc('I48.20').  % Chronic atrial fibrillation, unspecified
is_cc('I50.22').  % Chronic systolic congestive heart failure
is_cc('I50.30').  % Unspecified diastolic congestive heart failure
is_cc('I73.9').  % Peripheral vascular disease, unspecified
is_cc('I82.401').  % Acute DVT of unspecified deep vein of right lower extremity
is_cc('J15.9').  % Unspecified bacterial pneumonia
is_cc('J18.9').  % Pneumonia, unspecified organism
is_cc('J44.0').  % COPD with acute lower respiratory infection
is_cc('J44.1').  % COPD with acute exacerbation
is_cc('K20.0').  % Eosinophilic esophagitis
is_cc('K20.9').  % Esophagitis, unspecified
is_cc('K21.0').  % Gastro-esophageal reflux disease with esophagitis
is_cc('K22.11').  % Ulcer of esophagus with bleeding
is_cc('K25.0').  % Gastric ulcer, acute with hemorrhage
is_cc('K25.2').  % Gastric ulcer, acute with both hemorrhage and perforation
is_cc('K25.4').  % Gastric ulcer, chronic with hemorrhage
is_cc('K26.0').  % Duodenal ulcer, acute with hemorrhage
is_cc('K26.4').  % Duodenal ulcer, chronic with hemorrhage
is_cc('K27.0').  % Peptic ulcer, unspecified, acute with hemorrhage
is_cc('K28.0').  % Gastrojejunal ulcer, acute with hemorrhage
is_cc('K29.01').  % Acute gastritis with bleeding
is_cc('K31.84').  % Gastroparesis
is_cc('K57.01').  % Diverticulosis of sm intestine with perforation/abscess and bleeding
is_cc('K57.11').  % Diverticulosis of large intestine with bleeding
is_cc('K57.31').  % Diverticulosis of large intestine with bleeding NOS
is_cc('K92.0').  % Hematemesis
is_cc('K92.1').  % Melena
is_cc('K92.2').  % Gastrointestinal hemorrhage, unspecified
is_cc('L02.01').  % Cutaneous abscess of face
is_cc('L02.211').  % Cutaneous abscess of abdominal wall
is_cc('L02.31').  % Cutaneous abscess of buttock
is_cc('L02.611').  % Cutaneous abscess of right foot
is_cc('L02.619').  % Cutaneous abscess of foot, unspecified
is_cc('L03.011').  % Cellulitis of right finger
is_cc('L03.012').  % Cellulitis of left finger
is_cc('L03.019').  % Cellulitis of finger, unspecified
is_cc('L03.111').  % Cellulitis of right axilla
is_cc('L03.112').  % Cellulitis of left axilla
is_cc('L03.113').  % Cellulitis of right upper limb
is_cc('L03.114').  % Cellulitis of left upper limb
is_cc('L03.115').  % Cellulitis of right lower limb
is_cc('L03.116').  % Cellulitis of left lower limb
is_cc('L03.211').  % Cellulitis of face
is_cc('L03.311').  % Cellulitis of abdominal wall
is_cc('L03.313').  % Cellulitis of back [any part, except buttock]
is_cc('L03.317').  % Cellulitis of buttock
is_cc('L03.319').  % Cellulitis of trunk, unspecified
is_cc('L03.90').  % Cellulitis, unspecified
is_cc('L03.91').  % Acute lymphangitis, unspecified
is_cc('M17.11').  % Unilateral primary osteoarthritis, right knee
is_cc('M17.12').  % Unilateral primary osteoarthritis, left knee
is_cc('N10').  % Acute pyelonephritis
is_cc('N11.0').  % Nonobstructive reflux-associated chronic pyelonephritis
is_cc('N11.1').  % Chronic obstructive pyelonephritis
is_cc('N11.8').  % Other chronic tubulo-interstitial nephritis
is_cc('N11.9').  % Chronic tubulo-interstitial nephritis, unspecified
is_cc('N12').  % Tubulo-interstitial nephritis, NOS
is_cc('N13.6').  % Pyonephrosis
is_cc('N17.9').  % Acute kidney failure, unspecified
is_cc('N18.1').  % Chronic kidney disease, stage 1
is_cc('N18.2').  % Chronic kidney disease, stage 2 (mild)
is_cc('N18.30').  % Chronic kidney disease, stage 3 unspecified
is_cc('N18.31').  % Chronic kidney disease, stage 3a
is_cc('N18.32').  % Chronic kidney disease, stage 3b
is_cc('N18.4').  % Chronic kidney disease, stage 4 (severe)
is_cc('N18.9').  % Chronic kidney disease, unspecified
is_cc('N19').  % Unspecified kidney failure
is_cc('N30.00').  % Acute cystitis without hematuria
is_cc('N30.01').  % Acute cystitis with hematuria
is_cc('N30.10').  % Interstitial cystitis (chronic) without hematuria
is_cc('N30.40').  % Irradiation cystitis without hematuria
is_cc('N30.80').  % Other cystitis without hematuria
is_cc('N30.90').  % Cystitis, unspecified without hematuria
is_cc('N39.0').  % Urinary tract infection, site not specified
is_cc('N40.1').  % Benign prostatic hyperplasia with lower urinary tract symptoms
is_cc('R65.20').  % Severe sepsis without septic shock
is_cc('Z99.2').  % Dependence on renal dialysis

% ───────────────────────────────────────────────────────────────
% EXCLUDES1 — codes that can NEVER be coded simultaneously (12)
% ───────────────────────────────────────────────────────────────

excludes1('I50.1', 'I50.20').  % LV failure vs systolic HF: use the most specific subtype
excludes1('I50.1', 'I50.30').  % LV failure vs diastolic HF: use the most specific subtype
excludes1('I50.1', 'I50.40').  % LV failure vs combined HF: combined already implies LV
excludes1('A41.9', 'R78.81').  % Sepsis vs bacteremia NOS: sepsis supersedes bacteremia
excludes1('A40.9', 'R78.81').  % Streptococcal sepsis vs bacteremia: sepsis is higher specificity
excludes1('R65.20', 'R65.21').  % Severe sepsis w/o shock vs w/ shock: choose one
excludes1('N10', 'N11.9').  % Acute pyelonephritis vs chronic: cannot be simultaneous
excludes1('N17.9', 'N19').  % AKI (unspecified) vs unspecified renal failure: AKI is more specific
excludes1('F20.9', 'F25.9').  % Schizophrenia NOS vs schizoaffective NOS: use most specific diagnosis
excludes1('L03.90', 'L03.319').  % Cellulitis unspecified vs trunk unspecified: use specific site
excludes1('K92.2', 'K92.0').  % GI hemorrhage unspecified vs hematemesis: code both only if distinct
excludes1('K92.2', 'K92.1').  % GI hemorrhage unspecified vs melena: code the specific manifestation

% ───────────────────────────────────────────────────────────────
% EXCLUDES2 — codes that may co-exist; code both when clinically present (16)
% ───────────────────────────────────────────────────────────────

excludes2('I50.9', 'I11.0').  % HcasF + hypertensive HF: if HTN is causal use I11.0 as principal; note both
excludes2('I50.9', 'I13.0').  % HF + hypertensive CKD+HF: use combination code I13.x; note HF separately
excludes2('A41.9', 'J18.9').  % Sepsis + pneumonia: code both when pneumonia is documented source
excludes2('A41.9', 'N39.0').  % Sepsis + UTI: code both when UTI is the identified source
excludes2('A41.9', 'L03.90').  % Sepsis + cellulitis: code both when skin infection is source
excludes2('N17.9', 'N18.9').  % AKI superimposed on CKD: code both
excludes2('N17.9', 'N18.4').  % AKI on CKD stage 4: code both (N17.9 + N18.4)
excludes2('N17.9', 'N18.5').  % AKI on CKD stage 5: code both (N17.9 + N18.5)
excludes2('N18.9', 'I12.9').  % CKD + hypertensive CKD: use combination I12.x; note CKD stage separately
excludes2('F20.9', 'F19.959').  % Schizophrenia + poly-substance use: code both when independent
excludes2('F20.9', 'F10.20').  % Schizophrenia + alcohol dependence: code both when independent
excludes2('L03.90', 'E11.621').  % Cellulitis + type 2 DM with foot ulcer: code both
excludes2('Z96.651', 'M17.11').  % Knee prosthesis + osteoarthritis right knee: code both
excludes2('Z96.641', 'M16.11').  % Hip prosthesis + osteoarthritis right hip: code both
excludes2('N39.0', 'N10').  % UTI + acute pyelonephritis: code pyelonephritis first; UTI is less specific
excludes2('K21.9', 'K20.9').  % GERD without esophagitis + esophagitis: if esophagitis present, use K21.0

% ───────────────────────────────────────────────────────────────
% CODE-FIRST DIRECTIVES — sequencing constraints (14)
% code_first(Manifestation, RequiredPrimary)
% ───────────────────────────────────────────────────────────────

code_first('R65.20', 'A41.9').  % Severe sepsis: code underlying organism (A41.x) before R65.20
code_first('R65.20', 'A40.9').  % Severe sepsis: streptococcal sepsis coded before R65.20
code_first('R65.21', 'A41.9').  % Septic shock: sequencing after causative sepsis code (A41.x)
code_first('R65.21', 'A40.9').  % Septic shock: sequencing after streptococcal sepsis
code_first('I50.22', 'I11.0').  % Chronic systolic HF due to HTN: sequence I11.0 first
code_first('I50.32', 'I11.0').  % Chronic diastolic HF due to HTN: sequence I11.0 first
code_first('N17.9', 'N18.31').  % AKI on CKD 3a: sequence the CKD stage first
code_first('N17.9', 'N18.32').  % AKI on CKD 3b: sequence the CKD stage first
code_first('N17.9', 'N18.4').  % AKI on CKD 4: sequence CKD stage 4 first
code_first('N17.9', 'N18.5').  % AKI on CKD 5 / ESRD: sequence CKD stage first
code_first('N18.6', 'Z99.2').  % ESRD: also assign Z99.2 when patient is on dialysis
code_first('F06.0', 'G20').  % Psychotic d/o due to Parkinson's: sequence the neurological cause first
code_first('F06.2', 'G20').  % Psychotic d/o with delusions due to Parkinson's: sequence cause first
code_first('L03.115', 'E11.621').  % Diabetic lower-limb cellulitis: sequence diabetes complication code first

% ── END OF GAVEL DATALOG RULES ──
