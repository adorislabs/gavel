#!/usr/bin/env python3
"""
comparison_test.py — GAVEL vs Vanilla LLM on Feng et al. (2025) dataset

Experiment 3: Loads discharge summaries from drg_samples.csv where the
ground-truth DRG is one of our 10 TARGET_CODES.  Runs both:
  (A) Vanilla LLM — single LLM call, raw note, no M0/M3/M4
  (B) GAVEL      — full pipeline (M0→M3→M1→M2→M4)

Outputs comparison_results.json + prints a summary table.

Usage:
    cd gavel/
    python comparison_test.py              # full pipeline comparison
    python comparison_test.py --offline    # GAVEL offline (M0+M3 only) + baseline
    python comparison_test.py --limit 5   # first 5 matching cases only
"""
from __future__ import annotations
import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime

sys.path.insert(0, os.path.dirname(__file__))

from config import DRG_SAMPLES, TARGET_CODES, OUTPUT_DIR
from llm_baseline import predict as baseline_predict
from run_demo import run_m0, run_m3_drg, run_m1, run_m2, run_m4_drg, run_entropy


# ── Data loader ───────────────────────────────────────────────────────────────
def load_feng_cases(limit: int | None = None) -> list[dict]:
    """
    Load discharge summaries from Feng et al. drg_samples.csv.
    Keeps only rows where drg_code is in TARGET_CODES.
    Deduplicates by (discharge_summary, drg_code) to avoid counting N-shot
    duplicates as separate test cases.
    """
    cases = []
    seen: set[tuple] = set()

    with open(DRG_SAMPLES, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            raw_code = row.get("drg_code", "").strip()
            if not raw_code.isdigit():
                continue
            code = int(raw_code)
            if code not in TARGET_CODES:
                continue

            summary = row.get("discharge_summary", "").strip()
            key = (summary[:100], code)  # dedup by first 100 chars + code
            if key in seen:
                continue
            seen.add(key)

            cases.append({
                "discharge_summary": summary,
                "drg_code": code,
                "sample_type": row.get("sample_type", ""),
                "sample_no": row.get("sample_no", ""),
            })

    if limit:
        cases = cases[:limit]
    return cases


# ── GAVEL runner ──────────────────────────────────────────────────────────────
def run_gavel(case: dict, offline: bool = False) -> dict:
    """
    Run the full GAVEL pipeline on a single case.
    Returns a flat result dict compatible with comparison output.
    """
    summary = case["discharge_summary"]
    true_code = case["drg_code"]
    t0 = time.time()

    # M0 — evidence locking
    m0 = run_m0(summary)
    evidence_map = m0.pop("_evidence_map")

    # M3 — rule engine
    m3 = run_m3_drg(evidence_map)

    if offline:
        proved = m3["proved_codes"]
        predicted = proved[0] if proved else None
        return {
            "mode": "GAVEL_OFFLINE",
            "predicted_code": predicted,
            "top3": proved[:3],
            "correct": predicted == true_code,
            "m3_proved": proved,
            "confidence": 0.9 if proved else 0.0,
            "resolution_type": "M3_PROVED" if proved else "NO_VERDICT",
            "elapsed_seconds": round(time.time() - t0, 2),
            "m0_facts": m0["n_facts_active"],
        }

    # M1 — proposer
    m1 = run_m1(summary, evidence_map, m3["summary_for_llm"], "DRG")

    # Entropy routing
    entropy_out = run_entropy(m1, m3["_proved"])

    # M2 — critique (always run for fair comparison; entropy result is logged only)
    m2 = run_m2(summary, evidence_map, m1["_result"], m3["summary_for_llm"], "DRG")

    # M4 — vote resolution
    m4 = run_m4_drg(m1, m2, m3, evidence_map)

    predicted_codes = m4["final_codes"]
    predicted = predicted_codes[0] if predicted_codes else None

    return {
        "mode": "GAVEL_FULL",
        "predicted_code": predicted,
        "top3": predicted_codes[:3],
        "correct": predicted == true_code,
        "m3_proved": m3["proved_codes"],
        "m1_codes": m1["predicted_codes"],
        "m2_verdict": m2["verdict"],
        "confidence": m4["confidence"],
        "resolution_type": m4["resolution_type"],
        "entropy_skipped_m2": entropy_out.get("skip_m2", False),
        "elapsed_seconds": round(time.time() - t0, 2),
        "m0_facts": m0["n_facts_active"],
        "audit_trail": m4.get("audit_trail", ""),
    }


# ── Main comparison runner ────────────────────────────────────────────────────
def run_comparison(cases: list[dict], offline: bool = False) -> list[dict]:
    results = []

    print(f"\n{'='*65}")
    print(f"  EXPERIMENT 3: GAVEL vs Vanilla LLM Comparison")
    print(f"  Source: Feng et al. (2025) drg_samples.csv")
    print(f"  Cases: {len(cases)}  |  Target DRGs: {sorted(TARGET_CODES)}")
    print(f"  GAVEL mode: {'OFFLINE (M0+M3)' if offline else 'FULL pipeline'}")
    print(f"{'='*65}")

    for i, case in enumerate(cases):
        true_code = case["drg_code"]
        print(f"\n[{i+1}/{len(cases)}] True DRG: {true_code}  "
              f"summary_len={len(case['discharge_summary'])}")

        # --- Vanilla LLM baseline ---
        print("  Running baseline...", end=" ", flush=True)
        baseline = baseline_predict(case["discharge_summary"])
        bl_correct = baseline["predicted_code"] == true_code
        mark_bl = "✓" if bl_correct else "✗"
        print(f"{mark_bl} predicted={baseline['predicted_code']} "
              f"({baseline['elapsed_seconds']}s)")

        # --- GAVEL ---
        print("  Running GAVEL...", end=" ", flush=True)
        try:
            gavel = run_gavel(case, offline=offline)
            gv_correct = gavel["correct"]
            mark_gv = "✓" if gv_correct else "✗"
            print(f"{mark_gv} predicted={gavel['predicted_code']} "
                  f"[{gavel['resolution_type']}] ({gavel['elapsed_seconds']}s)")
        except Exception as exc:
            print(f"ERROR: {exc}")
            gavel = {
                "mode": "GAVEL_ERROR",
                "predicted_code": None,
                "top3": [],
                "correct": False,
                "error": str(exc),
                "elapsed_seconds": 0.0,
            }

        results.append({
            "case_index": i + 1,
            "true_code": true_code,
            "summary_length": len(case["discharge_summary"]),
            "source": "Feng_et_al_2025",
            "baseline": {
                "predicted_code": baseline["predicted_code"],
                "top3": baseline["top3"],
                "correct": bl_correct,
                "reasoning": baseline["reasoning"],
                "confidence": baseline["confidence"],
                "elapsed_seconds": baseline["elapsed_seconds"],
                "error": baseline["error"],
            },
            "gavel": gavel,
        })

    return results


def _print_summary(results: list[dict], offline: bool):
    n = len(results)
    bl_correct = sum(1 for r in results if r["baseline"]["correct"])
    gv_correct = sum(1 for r in results if r["gavel"].get("correct", False))

    bl_acc = bl_correct / n if n else 0.0
    gv_acc = gv_correct / n if n else 0.0

    # Hallucination: predicted code not in TARGET_CODES
    bl_halluc = sum(
        1 for r in results
        if r["baseline"]["predicted_code"] not in TARGET_CODES
        and r["baseline"]["error"] is None
    )
    gv_halluc = sum(
        1 for r in results
        if r["gavel"].get("predicted_code") not in TARGET_CODES
        and r["gavel"].get("predicted_code") is not None
    )

    mode_label = "GAVEL (offline)" if offline else "GAVEL (full)"
    print(f"\n{'='*65}")
    print(f"  EXPERIMENT 3 SUMMARY")
    print(f"{'='*65}")
    print(f"  {'Metric':<30} {'Baseline':>12} {mode_label:>18}")
    print(f"  {'-'*60}")
    print(f"  {'Cases evaluated':<30} {n:>12} {n:>18}")
    print(f"  {'Correct (top-1)':<30} {bl_correct:>12} {gv_correct:>18}")
    print(f"  {'Top-1 accuracy':<30} {bl_acc:>11.1%} {gv_acc:>17.1%}")
    print(f"  {'Out-of-scope predictions':<30} {bl_halluc:>12} {gv_halluc:>18}")
    print(f"{'='*65}")

    # Per-code breakdown
    from collections import defaultdict
    per_code: dict[int, dict] = defaultdict(lambda: {"n": 0, "bl": 0, "gv": 0})
    for r in results:
        c = r["true_code"]
        per_code[c]["n"] += 1
        if r["baseline"]["correct"]:
            per_code[c]["bl"] += 1
        if r["gavel"].get("correct"):
            per_code[c]["gv"] += 1

    print(f"\n  {'DRG':>5} {'Count':>6} {'Baseline':>10} {'GAVEL':>10}")
    print(f"  {'-'*35}")
    for code in sorted(per_code):
        d = per_code[code]
        bl_str = f"{d['bl']}/{d['n']}"
        gv_str = f"{d['gv']}/{d['n']}"
        print(f"  {code:>5} {d['n']:>6} {bl_str:>10} {gv_str:>10}")


def _save_results(results: list[dict], offline: bool):
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    mode = "offline" if offline else "full"
    n = len(results)
    bl_correct = sum(1 for r in results if r["baseline"]["correct"])
    gv_correct = sum(1 for r in results if r["gavel"].get("correct", False))

    output = {
        "experiment": "Experiment_3_GAVEL_vs_Baseline",
        "source": "Feng_et_al_2025_drg_samples.csv",
        "timestamp": datetime.now().isoformat(),
        "gavel_mode": f"GAVEL_{mode.upper()}",
        "n_cases": n,
        "baseline_accuracy": round(bl_correct / n, 4) if n else 0,
        "gavel_accuracy": round(gv_correct / n, 4) if n else 0,
        "target_codes": sorted(TARGET_CODES),
        "cases": results,
    }

    path = os.path.join(OUTPUT_DIR, f"exp_3_comparison_{mode}_{ts}.json")
    with open(path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\n  Results saved to: {path}")
    return path, output


def main():
    parser = argparse.ArgumentParser(description="GAVEL vs Vanilla LLM comparison")
    parser.add_argument("--offline", action="store_true",
                        help="Run GAVEL in M0+M3 offline mode (no LLM calls for GAVEL)")
    parser.add_argument("--limit", type=int, default=None,
                        help="Limit to first N matching cases")
    args = parser.parse_args()

    cases = load_feng_cases(limit=args.limit)
    if not cases:
        print("ERROR: No matching cases found in drg_samples.csv")
        sys.exit(1)

    print(f"Loaded {len(cases)} cases from Feng et al. dataset matching TARGET_CODES")

    results = run_comparison(cases, offline=args.offline)
    _print_summary(results, offline=args.offline)
    path, output = _save_results(results, offline=args.offline)

    # Compact summary line for presentation
    print(f"\n  Baseline: {output['baseline_accuracy']:.1%}  |  "
          f"GAVEL: {output['gavel_accuracy']:.1%}  |  "
          f"Gap: +{(output['gavel_accuracy'] - output['baseline_accuracy']):.1%}")


if __name__ == "__main__":
    main()
