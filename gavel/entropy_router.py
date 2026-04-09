"""
Entropy-Based Routing (H5)

Computes Shannon entropy from M1's confidence distribution to decide
whether M2 (adversarial critique) is needed.

Principle: When the proposer is highly confident (low entropy), the
critique loop adds cost but no accuracy. When uncertain (high entropy),
adversarial verification catches errors.

In production, this would use token-level logprobs from the model API.
For this prototype, we use M1's self-reported confidence distribution
as a proxy — still captures the architectural concept.
"""
from __future__ import annotations
import math
from typing import Dict, List, Optional


def compute_entropy(confidence_dist: Dict[int, float]) -> float:
    """
    Compute Shannon entropy of a confidence distribution.

    H = -Σ p(x) * log2(p(x))

    Returns 0.0 for empty/degenerate distributions.
    Higher values = more uncertainty = need M2.
    """
    if not confidence_dist:
        return float("inf")  # No confidence info → always route to M2

    # Filter out zero/negative values and normalize
    probs = [p for p in confidence_dist.values() if p > 0]
    if not probs:
        return float("inf")

    total = sum(probs)
    if total <= 0:
        return float("inf")

    probs = [p / total for p in probs]

    entropy = 0.0
    for p in probs:
        if p > 0:
            entropy -= p * math.log2(p)

    return entropy


def should_skip_m2(
    m1_result: dict,
    m3_proved: List[int],
    entropy_threshold: float = 0.5,
) -> dict:
    """
    Decide whether to skip M2 based on entropy routing.

    Returns:
        {
            "skip_m2": bool,
            "entropy": float,
            "reason": str,
            "m1_m3_agreement": bool,
        }

    Routes to M2 (skip_m2=False) when:
    - Entropy > threshold (M1 is uncertain)
    - M1 and M3 disagree on top code
    - M1 returned no predictions
    - No confidence distribution available

    Skips M2 (skip_m2=True) when:
    - Entropy < threshold AND M1's top code is in M3's proved set
    """
    m1_codes = m1_result.get("predicted_codes", [])
    conf_dist = m1_result.get("confidence_distribution", {})

    # No predictions → always need M2
    if not m1_codes:
        return {
            "skip_m2": False,
            "entropy": float("inf"),
            "reason": "M1 returned no predictions",
            "m1_m3_agreement": False,
        }

    m1_top = m1_codes[0]
    entropy = compute_entropy(conf_dist)
    m1_m3_agree = m1_top in m3_proved

    # Decision logic
    if entropy == float("inf"):
        skip = False
        reason = "No confidence distribution available"
    elif entropy <= entropy_threshold and m1_m3_agree:
        skip = True
        reason = f"Low entropy ({entropy:.3f} ≤ {entropy_threshold}) + M1-M3 agreement on {m1_top}"
    elif entropy <= entropy_threshold and not m1_m3_agree:
        skip = False
        reason = f"Low entropy ({entropy:.3f}) but M1-M3 disagree (M1={m1_top}, M3={m3_proved})"
    else:
        skip = False
        reason = f"High entropy ({entropy:.3f} > {entropy_threshold})"

    return {
        "skip_m2": skip,
        "entropy": entropy,
        "reason": reason,
        "m1_m3_agreement": m1_m3_agree,
    }


def entropy_stats(routing_decisions: list) -> dict:
    """Summarize entropy routing decisions for a batch."""
    if not routing_decisions:
        return {}

    entropies = [d["entropy"] for d in routing_decisions if d["entropy"] != float("inf")]
    n_skipped = sum(1 for d in routing_decisions if d["skip_m2"])
    n_routed = len(routing_decisions) - n_skipped
    n_agreement = sum(1 for d in routing_decisions if d["m1_m3_agreement"])

    return {
        "n_total": len(routing_decisions),
        "n_skipped_m2": n_skipped,
        "n_routed_to_m2": n_routed,
        "skip_rate": n_skipped / len(routing_decisions) if routing_decisions else 0,
        "n_m1_m3_agreement": n_agreement,
        "mean_entropy": sum(entropies) / len(entropies) if entropies else 0,
        "min_entropy": min(entropies) if entropies else 0,
        "max_entropy": max(entropies) if entropies else 0,
    }
