"""
prompt_builder.py
-----------------
Assembles the full prompt following the paper's framework:
  system message = DRG taxonomy + classification guidelines
  user message   = many-shot examples + instructions + test input

This is basically the heart of the paper's approach -- the idea
that careful prompt engineering with domain knowledge + dynamic
examples can match supervised models.
"""
import os
import sys
import json
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config


# ---- system message template (adapted from the paper's prompt_framework.py) ----

SYSTEM_TEMPLATE = """Billing inpatient care relies on Multiple Severity Diagnostic Related Group (DRG) to report episodes of care for reimbursement. These episodes of care fall into procedures or primary diagnoses and further divided into unique DRG codes. The DRG taxonomy system is defined as the following in YAML format: 
<<TAXONOMY>>

In the above DRG taxonomy system, a 'description' categorizes primary diagnoses or procedures and CC/MCC state to be grouped under corresponding 'drg_code'. Acronym CC stands for 'complication or comorbidity' and MCC stands for 'major complication or comorbidity'.  

You are a medical coding expert. Strictly following the above given DRG taxonomy system, your job is to categorize a patient's hospital 'discharge summary' into <<TOPK>> most suitable DRG codes in high accuracy."""


USER_TEMPLATE = """You are tasked to find <<TOPK>> most suitable DRG code(s) for each hospital 'discharge_summary' given in {Input} as the following YAML format:
-   discharge_summary: //String              

To help you do the job with high confidence and accuracy, a set of 'discharge_summary' with corresponding true DRG code are provided as the following in YAML format:
<<EXAMPLES>>

==Instruction
Step 1: First use the given DRG taxonomy system and the examples provided above to learn the following:
  1.1 Use the 'description' as guide, learn how to identify the primary diagnoses or procedures from the 'discharge_summary' of each example. 
  1.2 Use the 'drg_code' in each example as ground truth and result from Step 1.1, learn how to match the identified primary diagnoses or procedures to <<TOPK>> most suitable DRG code(s) defined in the given DRG taxonomy system.   

Step 2: For each 'discharge_summary' given in {Input}, use the 'description' given in the DRG taxonomy system as guideline and leverage your learning outcome from Step 1, first identify the primary diagnoses or procedures mentioned in 'discharge_summary', then match <<TOPK>> DRG code(s) that are most suitable to classify this 'discharge summary'. If multiple conditions or procedures are present, prioritize them based on severity and relevance to the primary reason for hospitalization. You must not invent any code that cannot be found in the given DRG taxonomy system.

Step 3: Return result in JSON format as the following:
{"drg_code": [integer, integer, ...]}

==Input
"""


def build_taxonomy(guidelines):
    """
    organize guidelines into the taxonomy structure
    the paper uses (procedures vs primary diagnoses).
    for simplicity we just list them all.
    """
    taxonomy = {"codes": []}
    for g in guidelines:
        taxonomy["codes"].append({
            "drg_code": g["drg_code"],
            "description": g["description"],
        })
    return taxonomy


def build_system_message(guidelines, top_k=None):
    if top_k is None:
        top_k = config.TOP_K_PREDICT

    taxonomy = build_taxonomy(guidelines)
    taxonomy_yaml = yaml.dump(taxonomy, indent=2, default_flow_style=False)

    msg = SYSTEM_TEMPLATE
    msg = msg.replace("<<TAXONOMY>>", taxonomy_yaml)
    msg = msg.replace("<<TOPK>>", str(top_k))
    return msg


def build_user_message(similar_examples, test_summary, top_k=None):
    """
    similar_examples: list of {discharge_summary, drg_code} from RAG retriever
    test_summary: the discharge summary we want to predict
    """
    if top_k is None:
        top_k = config.TOP_K_PREDICT

    # format the N-shot examples as YAML
    examples_for_yaml = []
    for ex in similar_examples:
        examples_for_yaml.append({
            "discharge_summary": ex["discharge_summary"],
            "drg_code": ex["drg_code"],
        })
    examples_yaml = yaml.dump(examples_for_yaml, indent=2, default_flow_style=False)

    msg = USER_TEMPLATE
    msg = msg.replace("<<EXAMPLES>>", examples_yaml)
    msg = msg.replace("<<TOPK>>", str(top_k))

    # append the test input
    test_input = yaml.dump([{"discharge_summary": test_summary}], indent=2)
    msg += test_input

    return msg


def build_full_prompt(guidelines, similar_examples, test_summary, top_k=None):
    """returns the [system, user] message list ready for the API"""
    sys_msg = build_system_message(guidelines, top_k)
    usr_msg = build_user_message(similar_examples, test_summary, top_k)
    return sys_msg, usr_msg
