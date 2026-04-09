"""
GAVEL Pipeline Orchestrator

Runs the full M0 → M3 → M1 → M2 → M4 pipeline with:
  - Optional re-loop (M4 → M1 when confidence is low)
  - Ablation modes (skip M2, skip M3, etc.)
  - No sleep between samples (API won't rate limit)
  - Rich output with audit trails and timing
  - Automatic comparison against RP1 baseline
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from typing import List, Dict, Optional

sys.path.insert(0, os.path.dirname(__file__))

from config import SYNTHETIC_TEST, OUTPUT_DIR, PROPOSER_MODEL, CRITIQUE_MODEL
from m0_extractor import extract_facts, build_evidence_map
from m3_logic_engine import (
    evaluate_rules, get_proved_codes, get_refuted_with_alternatives,
    format_verdicts_summary, check_mutual_exclusions, anchor_by_primary_dx,
)
from m1_proposer_v2 import propose
from m2_critique_v2 import critique
from m4_gate_v2 import resolve, should_reloop
from entropy_router import should_skip_m2, entropy_stats


# ---------------------------------------------------------------------------
# Pipeline modes
# ---------------------------------------------------------------------------
class PipelineMode:
    FULL = "full"                    # M0 → M3 → M1 → M2 → M4
    ENTROPY = "entropy"              # M0 → M3 → M1 → [H5 route] → M2? → M4
    NO_M2 = "no_m2"                  # M0 → M3 → M1 → M4 (ablation B7)
    NO_M3 = "no_m3"                  # M0 → M1 → M2 → M4 (ablation B5)
    M0_M3_ONLY = "m0_m3_only"        # M0 → M3 only, no LLM (ablation B7 extreme)
    SINGLE_PASS = "single_pass"      # Like FULL but no re-loop (ablation B6)


# ---------------------------------------------------------------------------
# Single-sample pipeline
# ---------------------------------------------------------------------------
def run_single(
    sample: dict,
    idx: int,
    mode: str = PipelineMode.FULL,
    verbose: bool = True,
    max_loops: int = 3,
) -> dict:
    """Run the GAVEL pipeline on one discharge summary."""
    summary = sample["discharge_summary"]
    true_code = sample["drg_code"]
    timings = {}

    # --- M0: Evidence Locking ---
    t0 = time.time()
    facts = extract_facts(summary)
    evidence_map = build_evidence_map(facts, summary)
    timings["m0"] = time.time() - t0

    # --- M3: Logic Engine ---
    if mode != PipelineMode.NO_M3:
        t0 = time.time()
        verdicts = evaluate_rules(evidence_map)
        # Primary-dx anchoring: rerank proved codes using M0's admission signal
        verdicts = anchor_by_primary_dx(verdicts, evidence_map.get("primary_dx_group"))
        proved = get_proved_codes(verdicts)
        refuted_alts = get_refuted_with_alternatives(verdicts)
        exclusions = check_mutual_exclusions(verdicts)
        m3_summary = format_verdicts_summary(verdicts)
        timings["m3"] = time.time() - t0
    else:
        verdicts, proved, refuted_alts, exclusions = [], [], {}, []
        m3_summary = "Logic engine disabled for this run."
        timings["m3"] = 0.0

    # --- M0+M3 only mode ---
    if mode == PipelineMode.M0_M3_ONLY:
        return _build_result(
            idx=idx, true_code=true_code,
            predicted_codes=proved[:3],
            m1_result={"predicted_codes": [], "reasoning": "N/A", "severity_assessment": "N/A", "key_evidence": []},
            m2_result={"verdict": "N/A", "issues": [], "severity_assessment": "N/A", "recommended_codes": [], "reasoning": "N/A"},
            resolution_type="M0_M3_ONLY",
            confidence=0.85 if proved else 0.0,
            audit_trail=f"M0+M3 only: proved={proved}",
            evidence_map=evidence_map, verdicts=verdicts,
            timings=timings, n_loops=0,
        )

    # --- M1 → M2 → M4 loop ---
    m1_result = None
    m2_result = None
    resolution = None
    n_loops = 0
    routing_decision = None

    for loop in range(max_loops if mode in (PipelineMode.FULL, PipelineMode.ENTROPY) else 1):
        n_loops = loop + 1

        # --- M1: Proposer ---
        t0 = time.time()
        m1_result = propose(summary, evidence_map, m3_summary)
        timings[f"m1_loop{loop}"] = time.time() - t0

        # --- Entropy Routing (H5) ---
        skip_m2 = False
        if mode == PipelineMode.ENTROPY and loop == 0:
            routing_decision = should_skip_m2(m1_result, proved)
            skip_m2 = routing_decision["skip_m2"]
            if verbose:
                h = routing_decision["entropy"]
                h_str = f"{h:.3f}" if h != float("inf") else "∞"
                print(f"    H5: entropy={h_str}, skip_m2={skip_m2} ({routing_decision['reason']})")

        # --- M2: Critique ---
        if mode in (PipelineMode.NO_M2,) or skip_m2:
            m2_result = {
                "verdict": "ACCEPT", "issues": [],
                "severity_assessment": "UNKNOWN",
                "recommended_codes": m1_result.get("predicted_codes", []),
                "reasoning": "M2 skipped" + (" (entropy routing)" if skip_m2 else ""),
            }
            timings[f"m2_loop{loop}"] = 0.0
        else:
            t0 = time.time()
            m2_result = critique(summary, evidence_map, m1_result, m3_summary)
            timings[f"m2_loop{loop}"] = time.time() - t0

        # --- M4: Resolution ---
        t0 = time.time()
        resolution = resolve(
            m1_result, m2_result, proved, refuted_alts, evidence_map, loop,
        )
        timings[f"m4_loop{loop}"] = time.time() - t0

        # Check if re-loop needed
        if mode in (PipelineMode.FULL, PipelineMode.ENTROPY) and should_reloop(resolution, loop, max_loops):
            if verbose:
                print(f"    Re-loop {loop+1}: conf={resolution.confidence:.2f}, type={resolution.resolution_type}")
            continue
        break

    # Total M1/M2 time
    timings["m1_total"] = sum(v for k, v in timings.items() if k.startswith("m1_"))
    timings["m2_total"] = sum(v for k, v in timings.items() if k.startswith("m2_"))
    timings["total"] = sum(v for v in timings.values() if isinstance(v, float))

    if verbose:
        _print_sample(idx, true_code, evidence_map, proved, m1_result, m2_result, resolution, timings, n_loops)

    return _build_result(
        idx=idx, true_code=true_code,
        predicted_codes=resolution.final_codes,
        m1_result=m1_result, m2_result=m2_result,
        resolution_type=resolution.resolution_type,
        confidence=resolution.confidence,
        audit_trail=resolution.audit_trail,
        evidence_map=evidence_map, verdicts=verdicts,
        timings=timings, n_loops=n_loops,
        disagreement=resolution.disagreement,
        routing_decision=routing_decision,
    )


def _build_result(**kwargs) -> dict:
    """Build a result dict."""
    true_code = kwargs["true_code"]
    predicted = kwargs["predicted_codes"]
    return {
        "idx": kwargs["idx"],
        "true_code": true_code,
        "predicted_codes": predicted,
        "correct_top1": len(predicted) > 0 and predicted[0] == true_code,
        "correct_top3": true_code in predicted[:3],
        "confidence": kwargs["confidence"],
        "resolution": kwargs["resolution_type"],
        "n_facts": kwargs["evidence_map"].get("n_active", 0),
        "has_mcc": kwargs["evidence_map"].get("has_mcc", False),
        "has_cc": kwargs["evidence_map"].get("has_cc", False),
        "m3_proved": get_proved_codes(kwargs.get("verdicts", [])),
        "m1_codes": kwargs["m1_result"].get("predicted_codes", []),
        "m2_codes": kwargs["m2_result"].get("recommended_codes", []),
        "m2_verdict": kwargs["m2_result"].get("verdict", ""),
        "audit_trail": kwargs["audit_trail"],
        "n_loops": kwargs.get("n_loops", 0),
        "timing": kwargs["timings"],
        "disagreement": kwargs.get("disagreement"),
        "routing": kwargs.get("routing_decision"),
    }


def _print_sample(idx, true_code, evidence_map, proved, m1, m2, resolution, timings, n_loops):
    """Print a concise summary for one sample."""
    mark = "✓" if resolution.final_codes and resolution.final_codes[0] == true_code else "✗"
    print(f"\n{'='*60}")
    print(f"Sample {idx}: True DRG = {true_code}")
    print(f"{'='*60}")
    print(f"  M0: {evidence_map['n_active']} facts, mcc={evidence_map['has_mcc']}, cc={evidence_map['has_cc']} ({timings['m0']:.3f}s)")
    if proved:
        print(f"  M3: PROVED {proved} ({timings.get('m3', 0):.3f}s)")
    else:
        print(f"  M3: no codes proved ({timings.get('m3', 0):.3f}s)")
    print(f"  M1: {m1.get('predicted_codes', [])} sev={m1.get('severity_assessment', '?')} ({timings.get('m1_total', 0):.1f}s)")
    print(f"  M2: {m2.get('verdict', '?')} → {m2.get('recommended_codes', [])} ({timings.get('m2_total', 0):.1f}s)")
    print(f"  M4: {resolution.final_codes} [{resolution.resolution_type}] conf={resolution.confidence:.2f}")
    if n_loops > 1:
        print(f"      (took {n_loops} loops)")
    print(f"  {mark} result: true={true_code}, pred={resolution.final_codes[0] if resolution.final_codes else '?'}")


# ---------------------------------------------------------------------------
# Batch runner
# ---------------------------------------------------------------------------
def run_batch(
    test_data: List[dict],
    mode: str = PipelineMode.FULL,
    verbose: bool = True,
) -> List[dict]:
    """Run GAVEL on a batch of test cases. NO sleep between samples."""
    results = []
    for i, sample in enumerate(test_data):
        try:
            result = run_single(sample, i, mode=mode, verbose=verbose)
            results.append(result)
        except Exception as e:
            print(f"  ERROR on sample {i}: {e}")
            results.append({
                "idx": i, "true_code": sample["drg_code"],
                "predicted_codes": [], "correct_top1": False,
                "correct_top3": False, "error": str(e),
            })
    return results


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def evaluate(results: List[dict], label: str = "GAVEL") -> dict:
    """Compute comprehensive metrics."""
    n = len(results)
    if n == 0:
        return {}

    top1 = sum(1 for r in results if r.get("correct_top1")) / n
    top3 = sum(1 for r in results if r.get("correct_top3")) / n

    # Per-code metrics
    code_tp, code_fp, code_fn = Counter(), Counter(), Counter()
    for r in results:
        true = r["true_code"]
        pred = r["predicted_codes"][0] if r.get("predicted_codes") else None
        if pred == true:
            code_tp[true] += 1
        else:
            if pred is not None:
                code_fp[pred] += 1
            code_fn[true] += 1

    all_codes = sorted(set(code_tp) | set(code_fp) | set(code_fn))
    per_code = {}
    f1_sum = 0
    for code in all_codes:
        tp = code_tp[code]
        fp = code_fp[code]
        fn = code_fn[code]
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        per_code[code] = {"precision": prec, "recall": rec, "f1": f1, "tp": tp, "fp": fp, "fn": fn}
        f1_sum += f1
    macro_f1 = f1_sum / len(all_codes) if all_codes else 0.0

    # Resolution distribution
    res_dist = Counter(r.get("resolution", "unknown") for r in results)

    # Disagreements (for adversarial dataset)
    disagreements = [r for r in results if r.get("disagreement")]

    # Timing
    avg_time = sum(r.get("timing", {}).get("total", 0) for r in results) / n
    avg_confidence = sum(r.get("confidence", 0) for r in results) / n

    # Entropy routing stats
    routing_decisions = [r["routing"] for r in results if r.get("routing")]
    h5_stats = entropy_stats(routing_decisions) if routing_decisions else {}

    return {
        "label": label,
        "n_samples": n,
        "top1_accuracy": top1,
        "top3_accuracy": top3,
        "macro_f1": macro_f1,
        "per_code": per_code,
        "resolution_distribution": dict(res_dist),
        "avg_confidence": avg_confidence,
        "avg_time_per_sample": avg_time,
        "n_disagreements": len(disagreements),
        "entropy_routing": h5_stats,
        "errors": [r for r in results if "error" in r],
    }


def print_report(metrics: dict, baseline: Optional[dict] = None):
    """Print a formatted evaluation report."""
    print(f"\n{'='*60}")
    print(f"  {metrics['label']} — EVALUATION REPORT")
    print(f"{'='*60}")
    print(f"  Samples:          {metrics['n_samples']}")

    def _delta(key):
        if baseline and key in baseline:
            d = metrics[key] - baseline[key]
            return f"  (RP1: {baseline[key]:.3f}, Δ={d:+.3f})"
        return ""

    print(f"  Top-1 Accuracy:   {metrics['top1_accuracy']:.3f}{_delta('top1_accuracy')}")
    print(f"  Top-3 Accuracy:   {metrics['top3_accuracy']:.3f}{_delta('top3_accuracy')}")
    print(f"  Macro-F1:         {metrics['macro_f1']:.3f}{_delta('macro_f1')}")
    print(f"  Avg Confidence:   {metrics['avg_confidence']:.3f}")
    print(f"  Avg Time/Sample:  {metrics['avg_time_per_sample']:.1f}s")
    print(f"  Disagreements:    {metrics['n_disagreements']}")

    h5 = metrics.get("entropy_routing", {})
    if h5:
        print(f"\n  Entropy Routing (H5):")
        print(f"    Samples routed:  {h5.get('n_total', 0)}")
        print(f"    M2 skipped:      {h5.get('n_skipped_m2', 0)} ({h5.get('skip_rate', 0):.0%})")
        print(f"    M2 invoked:      {h5.get('n_routed_to_m2', 0)}")
        print(f"    M1-M3 agreement: {h5.get('n_m1_m3_agreement', 0)}")
        print(f"    Mean entropy:    {h5.get('mean_entropy', 0):.3f}")

    if metrics.get("resolution_distribution"):
        print(f"\n  Resolution Distribution:")
        for rtype, count in sorted(metrics["resolution_distribution"].items()):
            print(f"    {rtype:20s}: {count}")

    if metrics.get("per_code"):
        print(f"\n  Per-Code Breakdown:")
        print(f"    {'Code':>6}  {'Prec':>5}  {'Rec':>5}  {'F1':>5}  {'TP':>3}  {'FP':>3}  {'FN':>3}")
        print(f"    {'----':>6}  {'----':>5}  {'----':>5}  {'----':>5}  {'--':>3}  {'--':>3}  {'--':>3}")
        for code in sorted(metrics["per_code"]):
            m = metrics["per_code"][code]
            print(f"    {code:>6}  {m['precision']:5.3f}  {m['recall']:5.3f}  {m['f1']:5.3f}  {m['tp']:3d}  {m['fp']:3d}  {m['fn']:3d}")

    if metrics.get("errors"):
        print(f"\n  Errors: {len(metrics['errors'])}")
        for e in metrics["errors"][:5]:
            print(f"    Sample {e['idx']}: {e.get('error', 'unknown')}")

    print("=" * 60)


def load_rp1_baseline() -> Optional[dict]:
    """Load RP1 baseline metrics from its results file."""
    rp1_path = os.path.join(
        os.path.dirname(__file__), "..", "baseline", "intermediate_outputs.json"
    )
    if not os.path.exists(rp1_path):
        return None
    with open(rp1_path) as f:
        data = json.load(f)
    return data.get("metrics", {})


# ---------------------------------------------------------------------------
# Case analysis
# ---------------------------------------------------------------------------
def print_case_analysis(results: List[dict], rp1_samples: Optional[List] = None):
    """Print detailed case-by-case analysis for interesting cases."""
    print(f"\n{'='*60}")
    print("  CASE ANALYSIS — Where GAVEL differs from RP1")
    print(f"{'='*60}")

    # Load RP1 sample-level results
    if rp1_samples is None:
        rp1_path = os.path.join(
            os.path.dirname(__file__), "..", "baseline", "intermediate_outputs.json"
        )
        if os.path.exists(rp1_path):
            with open(rp1_path) as f:
                rp1_data = json.load(f)
            rp1_samples = rp1_data.get("samples", [])

    if not rp1_samples:
        print("  No RP1 baseline data available for comparison.")
        return

    # Map RP1 by 0-based index (RP1 uses 1-based sample_index)
    rp1_by_idx = {}
    for s in rp1_samples:
        rp1_by_idx[s["sample_index"] - 1] = s

    gavel_wins = []
    gavel_fails = []
    both_correct = 0
    both_wrong = 0

    for r in results:
        idx = r["idx"]
        gavel_ok = r.get("correct_top1", False)
        gavel_pred = (r.get("predicted_codes") or [None])[0]

        rp1 = rp1_by_idx.get(idx, {})
        rp1_pred = rp1.get("predicted_codes", [None])[0] if rp1 else None
        rp1_ok = rp1.get("top1_correct", False) if rp1 else None

        if gavel_ok and not rp1_ok:
            gavel_wins.append((r, rp1))
        elif not gavel_ok:
            gavel_fails.append((r, rp1))
        elif gavel_ok and rp1_ok:
            both_correct += 1
        else:
            both_wrong += 1

    # Summary
    print(f"\n  Both correct:        {both_correct}")
    print(f"  GAVEL wins (RP1 ✗):  {len(gavel_wins)}")
    print(f"  GAVEL fails:         {len(gavel_fails)}")

    # Detail: GAVEL's wins
    if gavel_wins:
        print(f"\n  --- GAVEL CORRECTIONS (RP1 errors caught) ---")
        for r, rp1 in gavel_wins:
            rp1_pred = rp1.get("predicted_codes", [None])[0] if rp1 else "?"
            true = r["true_code"]
            print(f"\n  Sample {r['idx']}: True={true}")
            print(f"    RP1:   predicted {rp1_pred} ✗")
            gavel_p = (r.get('predicted_codes') or [None])[0]
            print(f"    GAVEL: predicted {gavel_p} ✓")
            print(f"    M3 proved: {r.get('m3_proved', [])}")
            print(f"    Resolution: {r.get('resolution')} (conf={r.get('confidence', 0):.2f})")
            print(f"    Severity: mcc={r.get('has_mcc')}, cc={r.get('has_cc')}")
            if r.get("audit_trail"):
                print(f"    Audit: {r['audit_trail']}")

    # Detail: GAVEL's failures
    if gavel_fails:
        print(f"\n  --- GAVEL FAILURES ---")
        for r, rp1 in gavel_fails:
            rp1_pred = rp1.get("predicted_codes", [None])[0] if rp1 else "?"
            rp1_ok = rp1.get("top1_correct", False) if rp1 else False
            true = r["true_code"]
            print(f"\n  Sample {r['idx']}: True={true}")
            print(f"    RP1:   predicted {rp1_pred} {'✓' if rp1_ok else '✗'}")
            gavel_p = (r.get('predicted_codes') or [None])[0]
            print(f"    GAVEL: predicted {gavel_p} ✗")
            print(f"    M3 proved: {r.get('m3_proved', [])}")
            print(f"    M1: {r.get('m1_codes', [])}, M2: {r.get('m2_codes', [])}")
            print(f"    Resolution: {r.get('resolution')} (conf={r.get('confidence', 0):.2f})")
            print(f"    Audit: {r.get('audit_trail', '')}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="GAVEL Pipeline")
    parser.add_argument("--n-test", type=int, default=0, help="Number of test samples (0=all)")
    parser.add_argument("--sample-idx", type=int, default=-1, help="Run single sample by index")
    parser.add_argument("--mode", choices=["full", "entropy", "no_m2", "no_m3", "m0_m3_only", "single_pass"],
                        default="full", help="Pipeline mode")
    parser.add_argument("--quiet", action="store_true", help="Minimal output")
    parser.add_argument("--ablation", action="store_true", help="Run all ablation modes and compare")
    args = parser.parse_args()

    # Load test data
    with open(SYNTHETIC_TEST) as f:
        test_data = json.load(f)

    if args.n_test > 0:
        test_data = test_data[:args.n_test]

    # Header
    print(f"{'='*60}")
    print(f"GAVEL: Grounded Adversarial Verification with Evidence Locking")
    print(f"  Mode: {args.mode}")
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Proposer: {PROPOSER_MODEL}, Critique: {CRITIQUE_MODEL}")
    print(f"{'='*60}")
    print(f"Loaded {len(test_data)} test cases")

    rp1_baseline = load_rp1_baseline()

    # --- Single sample mode ---
    if args.sample_idx >= 0:
        result = run_single(test_data[args.sample_idx], args.sample_idx, mode=args.mode, verbose=True)
        out_path = os.path.join(OUTPUT_DIR, f"single_result_{args.sample_idx}.json")
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2, default=str)
        print(f"\nSaved to {out_path}")
        return

    # --- Ablation mode ---
    if args.ablation:
        modes = [PipelineMode.FULL, PipelineMode.ENTROPY, PipelineMode.NO_M2, PipelineMode.NO_M3, PipelineMode.M0_M3_ONLY]
        mode_labels = {
            PipelineMode.FULL: "GAVEL (full)",
            PipelineMode.ENTROPY: "GAVEL + H5",
            PipelineMode.NO_M2: "GAVEL − M2",
            PipelineMode.NO_M3: "GAVEL − M3",
            PipelineMode.M0_M3_ONLY: "M0 + M3 only",
        }
        all_metrics = []
        for mode in modes:
            label = mode_labels[mode]
            print(f"\n{'='*60}")
            print(f"  Running: {label}")
            print(f"{'='*60}")
            results = run_batch(test_data, mode=mode, verbose=not args.quiet)
            metrics = evaluate(results, label=label)
            all_metrics.append(metrics)
            print_report(metrics, baseline=rp1_baseline)

        # Comparison table
        print(f"\n{'='*60}")
        print(f"  ABLATION COMPARISON")
        print(f"{'='*60}")
        print(f"  {'Config':<20s}  {'Top-1':>6s}  {'Top-3':>6s}  {'F1':>6s}  {'Time':>6s}")
        if rp1_baseline:
            print(f"  {'RP1 (baseline)':<20s}  {rp1_baseline.get('top1_accuracy',0):6.3f}  {rp1_baseline.get('top3_accuracy',0):6.3f}  {rp1_baseline.get('macro_f1',0):6.3f}  {'N/A':>6s}")
        for m in all_metrics:
            print(f"  {m['label']:<20s}  {m['top1_accuracy']:6.3f}  {m['top3_accuracy']:6.3f}  {m['macro_f1']:6.3f}  {m['avg_time_per_sample']:5.1f}s")
        print("=" * 60)

        out_path = os.path.join(OUTPUT_DIR, f"ablation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
        with open(out_path, "w") as f:
            json.dump(all_metrics, f, indent=2, default=str)
        print(f"\nSaved to {out_path}")
        return

    # --- Standard batch mode ---
    results = run_batch(test_data, mode=args.mode, verbose=not args.quiet)
    metrics = evaluate(results, label=f"GAVEL ({args.mode})")
    print_report(metrics, baseline=rp1_baseline)
    print_case_analysis(results)

    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(OUTPUT_DIR, f"gavel_{args.mode}_{timestamp}.json")
    with open(out_path, "w") as f:
        json.dump({"metrics": metrics, "results": results}, f, indent=2, default=str)
    print(f"\nResults saved to {out_path}")

    # Save disagreements for future classifier training
    disagreements = [r["disagreement"] for r in results if r.get("disagreement")]
    if disagreements:
        dis_path = os.path.join(OUTPUT_DIR, f"disagreements_{timestamp}.json")
        with open(dis_path, "w") as f:
            json.dump(disagreements, f, indent=2, default=str)
        print(f"Logged {len(disagreements)} disagreements to {dis_path}")


if __name__ == "__main__":
    main()
