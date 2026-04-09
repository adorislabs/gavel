"""
M4 — Resolution Gate (Non-Generative)

Resolves M1/M2 disagreements using a principled hierarchy:
  1. M3 PROVED verdicts are authoritative (logic engine can't be wrong on binary rules)
  2. M2 REJECT overrides M1 on severity boundaries
  3. M1/M2 agreement = high confidence output
  4. Unresolved disagreements trigger re-loop (max 3)

Also logs all disagreements for building the adversarial resolution dataset
that will eventually train a learned boundary classifier (H4).

Resolution types (ordered by confidence):
  UNANIMOUS      — M1, M2, M3 all agree           → conf ≥ 0.95
  M3_PROVED      — M3 proves a code definitively   → conf ≥ 0.90
  M2_CORRECTION  — M2 rejects M1, provides fix     → conf ≥ 0.80
  MAJORITY       — 2/3 modules agree               → conf ≥ 0.70
  M1_DEFAULT     — Only M1 has a prediction        → conf ≥ 0.50
  RELOOP         — Unresolvable disagreement        → triggers retry
"""
from __future__ import annotations
import json
import os
from collections import Counter
from dataclasses import dataclass, asdict, field
from typing import List, Dict, Optional, Tuple


@dataclass
class Resolution:
    final_codes: List[int]
    resolution_type: str
    confidence: float
    vote_details: Dict
    audit_trail: str
    disagreement: Optional[Dict] = None   # logged when M1 ≠ M2 for dataset building

    def to_dict(self):
        return asdict(self)


def resolve(
    m1_result: dict,
    m2_result: dict,
    m3_proved: List[int],
    m3_refuted_alts: Dict[int, int],
    evidence_map: dict,
    loop_iteration: int = 0,
) -> Resolution:
    """
    Resolve M1/M2/M3 signals into a final DRG prediction.
    """
    m1_codes = m1_result.get("predicted_codes", [])
    m2_codes = m2_result.get("recommended_codes", [])
    m2_verdict = m2_result.get("verdict", "ACCEPT")

    # Build vote tally with weighted scoring
    votes = Counter()
    vote_log = {"m1": m1_codes, "m2": m2_codes, "m2_verdict": m2_verdict,
                "m3_proved": m3_proved, "m3_refuted_alts": m3_refuted_alts}

    # M3 PROVED codes get highest weight (logic engine is authoritative)
    for code in m3_proved:
        votes[code] += 3

    # Primary-diagnosis anchor: boost the proved code whose group matches admission reason
    primary_dx_group = evidence_map.get("primary_dx_group")
    if primary_dx_group and m3_proved:
        # Import here to avoid circular dependency
        from m3_logic_engine import load_rules as _load_rules
        _rules = _load_rules()
        for group_name, group in _rules.get("drg_groups", {}).items():
            if group_name == primary_dx_group:
                for code_str in group.get("codes", {}):
                    anchor_code = int(code_str)
                    if anchor_code in m3_proved:
                        votes[anchor_code] += 3  # equal weight to M3 PROVED
                        vote_log["primary_dx_anchor"] = anchor_code
                        break

    # M2 recommendations
    for code in m2_codes:
        votes[code] += 2

    # M1 proposals
    for i, code in enumerate(m1_codes):
        votes[code] += max(1, 3 - i)  # primary=3, secondary=2, tertiary=1

    # M2 REJECT penalty
    if m2_verdict == "REJECT" and m1_codes:
        votes[m1_codes[0]] -= 3

    # Check for agreement patterns
    m1_top = m1_codes[0] if m1_codes else None
    m2_top = m2_codes[0] if m2_codes else m1_top  # M2 defaults to accepting M1

    # When M3 proves multiple codes, use M1/M2 preferences to order them
    if len(m3_proved) > 1:
        m3_proved = _order_proved_by_preference(m3_proved, m1_codes, m2_codes)
    m3_top = m3_proved[0] if m3_proved else None

    # Log disagreement for future classifier training
    disagreement = None
    if m1_top and m2_top and m1_top != m2_top:
        disagreement = {
            "m1_code": m1_top,
            "m2_code": m2_top,
            "m3_proved": m3_proved,
            "m2_verdict": m2_verdict,
            "severity": {
                "has_mcc": evidence_map.get("has_mcc", False),
                "has_cc": evidence_map.get("has_cc", False),
            },
            "n_facts": evidence_map.get("n_active", 0),
        }

    # --- Resolution logic ---

    # Case 1: All three agree
    if m1_top and m1_top == m2_top == m3_top:
        return Resolution(
            final_codes=_rank_codes(votes),
            resolution_type="UNANIMOUS",
            confidence=0.98,
            vote_details=vote_log,
            audit_trail=f"All modules agree on DRG {m1_top}",
            disagreement=disagreement,
        )

    # Case 2: M3 proves a code and M1 or M2 agrees
    if m3_top:
        if m3_top == m1_top or m3_top == m2_top:
            return Resolution(
                final_codes=_rank_codes(votes),
                resolution_type="M3_PROVED",
                confidence=0.92,
                vote_details=vote_log,
                audit_trail=f"M3 proved DRG {m3_top}, confirmed by {'M1' if m3_top == m1_top else 'M2'}",
                disagreement=disagreement,
            )
        # M3 alone — still strong (logic engine is authoritative)
        return Resolution(
            final_codes=_rank_codes(votes),
            resolution_type="M3_PROVED",
            confidence=0.88,
            vote_details=vote_log,
            audit_trail=f"M3 proved DRG {m3_top} (M1={m1_top}, M2={m2_top})",
            disagreement=disagreement,
        )

    # Case 3: M2 rejects M1 and provides alternative
    if m2_verdict == "REJECT" and m2_top and m2_top != m1_top:
        return Resolution(
            final_codes=_rank_codes(votes),
            resolution_type="M2_CORRECTION",
            confidence=0.80,
            vote_details=vote_log,
            audit_trail=f"M2 rejected M1's DRG {m1_top}, recommends {m2_top}",
            disagreement=disagreement,
        )

    # Case 4: M1 and M2 agree (no M3)
    if m1_top and m1_top == m2_top:
        return Resolution(
            final_codes=_rank_codes(votes),
            resolution_type="MAJORITY",
            confidence=0.82,
            vote_details=vote_log,
            audit_trail=f"M1 and M2 agree on DRG {m1_top} (no M3 verdict)",
            disagreement=disagreement,
        )

    # Case 5: M2 accepts M1 (no specific recommendation)
    if m2_verdict == "ACCEPT" and m1_top:
        final = _rank_codes(votes)
        return Resolution(
            final_codes=final,
            resolution_type="M1_ACCEPTED",
            confidence=0.78,
            vote_details=vote_log,
            audit_trail=f"M2 accepted M1's proposal: DRG {m1_top}",
            disagreement=disagreement,
        )

    # Case 6: Fallback to highest-voted code
    if votes:
        return Resolution(
            final_codes=_rank_codes(votes),
            resolution_type="M1_DEFAULT",
            confidence=0.55,
            vote_details=vote_log,
            audit_trail=f"Fallback to vote-ranked codes (M1={m1_top}, M2={m2_top})",
            disagreement=disagreement,
        )

    # Case 7: No codes at all
    return Resolution(
        final_codes=[],
        resolution_type="NO_PREDICTION",
        confidence=0.0,
        vote_details=vote_log,
        audit_trail="No module produced a valid prediction",
        disagreement=disagreement,
    )


def _rank_codes(votes: Counter) -> List[int]:
    """Rank codes by vote count, return top-3."""
    return [code for code, _ in votes.most_common(3)]


def _order_proved_by_preference(m3_proved: List[int], m1_codes: List[int], m2_codes: List[int]) -> List[int]:
    """
    When M3 proves multiple codes, use M1/M2 preferences to determine
    the primary diagnosis code. M1/M2 read the clinical narrative and
    can distinguish primary from secondary diagnoses.
    """
    proved_set = set(m3_proved)
    ordered = []

    # Prefer M1's ordering (clinical narrative-informed)
    for code in m1_codes:
        if code in proved_set and code not in ordered:
            ordered.append(code)

    # Then M2's recommendations
    for code in m2_codes:
        if code in proved_set and code not in ordered:
            ordered.append(code)

    # Then remaining proved codes in original order
    for code in m3_proved:
        if code not in ordered:
            ordered.append(code)

    return ordered


def should_reloop(resolution: Resolution, loop_iteration: int, max_loops: int = 3) -> bool:
    """
    Decide if the case should be re-looped through M1→M2.
    Re-loop when confidence is too low and we haven't hit the max.
    """
    if loop_iteration >= max_loops:
        return False
    return resolution.confidence < 0.60 and resolution.resolution_type not in ("UNANIMOUS", "M3_PROVED")
