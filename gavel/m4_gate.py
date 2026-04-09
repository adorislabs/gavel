"""
M4 — Gate / Boundary Classifier
--------------------------------
Resolves disagreements between M1 (Proposer) and M2 (Critique).
Uses weighted voting across all module signals to produce the final
DRG prediction.

This is a non-generative, deterministic module.
"""
import sys
import os
from typing import List, Dict, Optional
from collections import Counter

sys.path.insert(0, os.path.dirname(__file__))


def resolve(
    m1_result: dict,
    m2_result: dict,
    m3_verdicts: list,
    evidence_map: dict,
) -> dict:
    """
    Final gate decision. Combines signals from M1, M2, M3 to produce
    the definitive DRG code prediction.

    Voting weights:
      - M3 PROVED verdict:  weight = 3 (deterministic logic is most trusted)
      - M2 recommended:     weight = 2 (adversarial verification)
      - M1 proposed:        weight = 1 (initial proposal, least trusted alone)

    Returns:
        {
          "final_codes": [int, ...],  # ordered top-k prediction
          "resolution": str,          # UNANIMOUS | M3_OVERRIDE | M2_OVERRIDE | MAJORITY | M1_DEFAULT
          "vote_details": dict,
          "audit_trail": str,
        }
    """
    from m3_logic import get_proved_codes, check_mutual_exclusion

    votes = Counter()
    audit_lines = []

    # --- M3 signal (highest weight) ---
    m3_proved = get_proved_codes(m3_verdicts)
    for code in m3_proved:
        votes[code] += 3
        audit_lines.append(f"M3 PROVED DRG {code} (weight=3)")

    # --- M2 signal ---
    m2_codes = m2_result.get("recommended_codes", [])
    for code in m2_codes:
        votes[code] += 2
        audit_lines.append(f"M2 recommends DRG {code} (weight=2)")

    # Check M2 critiques for rejections
    critiques = m2_result.get("critiques", [])
    for c in critiques:
        if c.get("verdict") == "REJECT":
            rejected_code = c.get("drg_code")
            if rejected_code:
                votes[rejected_code] -= 2  # penalize rejected codes
                audit_lines.append(f"M2 REJECTED DRG {rejected_code} (penalty=-2)")
            corrected = c.get("corrected_code")
            if corrected:
                votes[corrected] += 2
                audit_lines.append(f"M2 correction to DRG {corrected} (weight=2)")

    # --- M1 signal (lowest weight) ---
    m1_codes = m1_result.get("predicted_codes", [])
    for code in m1_codes:
        votes[code] += 1
        audit_lines.append(f"M1 proposes DRG {code} (weight=1)")

    # --- Mutual exclusion enforcement ---
    violations = check_mutual_exclusion(m3_verdicts)
    if violations:
        for v in violations:
            audit_lines.append(f"VIOLATION: {v}")

    # --- Determine resolution type ---
    if not votes:
        # Fallback: use M1 codes
        resolution = "M1_DEFAULT"
        final_codes = m1_codes[:3]
        audit_lines.append("No votes; defaulting to M1 proposals")
    else:
        # Sort by vote count, then by M3 proved status
        ranked = votes.most_common()
        final_codes = [code for code, _ in ranked if votes[code] > 0]

        # Determine resolution type
        if m3_proved and final_codes and final_codes[0] in m3_proved:
            if m1_codes and m2_codes and final_codes[0] == m1_codes[0] == m2_codes[0]:
                resolution = "UNANIMOUS"
            else:
                resolution = "M3_OVERRIDE"
        elif m2_codes and final_codes and final_codes[0] in m2_codes:
            resolution = "M2_OVERRIDE"
        elif final_codes:
            resolution = "MAJORITY"
        else:
            resolution = "M1_DEFAULT"
            final_codes = m1_codes[:3]

    # Limit to top_k
    final_codes = final_codes[:3]

    return {
        "final_codes": final_codes,
        "resolution": resolution,
        "vote_details": dict(votes),
        "audit_trail": "\n".join(audit_lines),
    }


def compute_confidence(m4_result: dict, m3_verdicts: list) -> float:
    """
    Compute an overall confidence score for the final prediction.
    Higher when all modules agree.
    """
    from m3_logic import get_proved_codes

    resolution = m4_result["resolution"]
    final_code = m4_result["final_codes"][0] if m4_result["final_codes"] else None

    base_confidence = {
        "UNANIMOUS": 0.95,
        "M3_OVERRIDE": 0.85,
        "M2_OVERRIDE": 0.75,
        "MAJORITY": 0.65,
        "M1_DEFAULT": 0.50,
    }.get(resolution, 0.40)

    # Boost if M3 proved the top code
    if final_code and final_code in get_proved_codes(m3_verdicts):
        base_confidence = min(base_confidence + 0.05, 0.99)

    return base_confidence
