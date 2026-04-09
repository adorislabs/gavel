"""
run_pipeline.py — GAVEL Full Pipeline Orchestrator
---------------------------------------------------
Runs the complete GAVEL pipeline:
  M0 (NER) → M3 (Logic) → M1 (Proposer) → M2 (Critique) → M4 (Gate)

Compares results against RP1 baseline and reports improvements.

Usage:
    python run_pipeline.py                    # run on all 50 synthetic test cases
    python run_pipeline.py --n-test 5         # run on first 5 cases
    python run_pipeline.py --sample-idx 3     # run on a single sample
"""
import os
import sys
import json
import time
import argparse
from datetime import datetime

sys.path.insert(0, os.path.dirname(__file__))
import config
from m0_ner import extract_facts, facts_to_evidence_map
from m3_logic import evaluate_all_rules, get_proved_codes, TARGET_CODES
from m1_proposer import propose
from m2_critique import critique
from m4_gate import resolve, compute_confidence


def load_test_data(n=None):
    """Load synthetic test cases from RP1 demo."""
    with open(config.SYNTHETIC_TEST, "r") as f:
        data = json.load(f)
    if n is not None:
        data = data[:n]
    return data


def run_single(sample: dict, idx: int, verbose: bool = True) -> dict:
    """
    Run the full GAVEL pipeline on a single discharge summary.
    Returns a detailed result dict with all intermediate outputs.
    """
    summary = sample["discharge_summary"]
    true_code = sample["drg_code"]

    if verbose:
        print(f"\n{'='*60}")
        print(f"Sample {idx}: True DRG = {true_code}")
        print(f"{'='*60}")

    # --- M0: NER Fact Extraction ---
    t0 = time.time()
    facts = extract_facts(summary)
    evidence_map = facts_to_evidence_map(facts)
    t_m0 = time.time() - t0

    if verbose:
        print(f"  M0: Extracted {len(facts)} facts ({t_m0:.2f}s)")
        print(f"      has_mcc={evidence_map['has_mcc']}, has_cc={evidence_map['has_cc']}")
        for f in facts[:5]:
            neg = " [NEG]" if f.negated else ""
            print(f"        {f.fact_id} [{f.label}] '{f.text}'{neg}")
        if len(facts) > 5:
            print(f"        ... and {len(facts)-5} more")

    # --- M3: Logic Engine ---
    t0 = time.time()
    verdicts = evaluate_all_rules(evidence_map)
    proved = get_proved_codes(verdicts)
    t_m3 = time.time() - t0

    if verbose:
        print(f"  M3: {len(proved)} PROVED codes: {proved} ({t_m3:.3f}s)")
        for v in verdicts:
            if v.status != "REFUTED":
                print(f"      DRG {v.drg_code}: {v.status} — {v.reason}")

    # --- M1: Proposer ---
    t0 = time.time()
    m1_result = propose(summary, evidence_map, verdicts)
    t_m1 = time.time() - t0

    if verbose:
        print(f"  M1: Proposed {m1_result['predicted_codes']} ({t_m1:.1f}s)")

    # --- M2: Critique ---
    t0 = time.time()
    m2_result = critique(summary, evidence_map, verdicts, m1_result)
    t_m2 = time.time() - t0

    if verbose:
        m2_codes = m2_result.get("recommended_codes", [])
        severity = m2_result.get("severity_assessment", "?")
        print(f"  M2: Recommended {m2_codes}, severity={severity} ({t_m2:.1f}s)")

    # --- M4: Gate / Final Decision ---
    t0 = time.time()
    m4_result = resolve(m1_result, m2_result, verdicts, evidence_map)
    confidence = compute_confidence(m4_result, verdicts)
    t_m4 = time.time() - t0

    final_codes = m4_result["final_codes"]
    correct_top1 = final_codes[0] == true_code if final_codes else False
    correct_topk = true_code in final_codes

    if verbose:
        symbol = "✓" if correct_top1 else "✗"
        print(f"  M4: Final = {final_codes} [{m4_result['resolution']}] "
              f"conf={confidence:.2f} ({t_m4:.3f}s)")
        print(f"  Result: {symbol} (true={true_code}, pred={final_codes[0] if final_codes else '?'})")

    return {
        "idx": idx,
        "true_code": true_code,
        "predicted_codes": final_codes,
        "correct_top1": correct_top1,
        "correct_topk": correct_topk,
        "confidence": confidence,
        "resolution": m4_result["resolution"],
        "n_facts": len(facts),
        "m3_proved": proved,
        "m1_codes": m1_result["predicted_codes"],
        "m2_codes": m2_result.get("recommended_codes", []),
        "m4_votes": m4_result["vote_details"],
        "audit_trail": m4_result["audit_trail"],
        "timing": {
            "m0": t_m0, "m1": t_m1, "m2": t_m2, "m3": t_m3, "m4": t_m4,
            "total": t_m0 + t_m1 + t_m2 + t_m3 + t_m4,
        },
    }


def run_batch(test_data: list, verbose: bool = True) -> list:
    """Run GAVEL on a batch of test cases."""
    results = []
    for i, sample in enumerate(test_data):
        try:
            result = run_single(sample, i, verbose=verbose)
            results.append(result)
        except Exception as e:
            print(f"  ERROR on sample {i}: {e}")
            results.append({
                "idx": i,
                "true_code": sample["drg_code"],
                "predicted_codes": [],
                "correct_top1": False,
                "correct_topk": False,
                "error": str(e),
            })

        # Rate limit buffer between samples
        if i < len(test_data) - 1:
            time.sleep(2)

    return results


def evaluate(results: list) -> dict:
    """Compute metrics from GAVEL results."""
    from collections import defaultdict

    total = len(results)
    top1_correct = sum(1 for r in results if r.get("correct_top1"))
    topk_correct = sum(1 for r in results if r.get("correct_topk"))

    # Per-code stats
    tp = defaultdict(int)
    fp = defaultdict(int)
    fn = defaultdict(int)
    all_codes = set()

    for r in results:
        true = r["true_code"]
        pred = r["predicted_codes"][0] if r.get("predicted_codes") else None
        all_codes.add(true)
        if pred is not None:
            all_codes.add(pred)
        if pred == true:
            tp[true] += 1
        else:
            fn[true] += 1
            if pred is not None:
                fp[pred] += 1

    f1_scores = []
    per_code = {}
    for code in sorted(all_codes):
        precision = tp[code] / (tp[code] + fp[code]) if (tp[code] + fp[code]) > 0 else 0
        recall = tp[code] / (tp[code] + fn[code]) if (tp[code] + fn[code]) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        f1_scores.append(f1)
        per_code[code] = {"precision": precision, "recall": recall, "f1": f1}

    macro_f1 = sum(f1_scores) / len(f1_scores) if f1_scores else 0

    # Resolution type distribution
    resolutions = defaultdict(int)
    for r in results:
        res = r.get("resolution", "UNKNOWN")
        resolutions[res] += 1

    avg_confidence = sum(r.get("confidence", 0) for r in results) / total if total else 0
    avg_time = sum(r.get("timing", {}).get("total", 0) for r in results) / total if total else 0

    metrics = {
        "n_samples": total,
        "top1_accuracy": top1_correct / total if total else 0,
        "top3_accuracy": topk_correct / total if total else 0,
        "macro_f1": macro_f1,
        "avg_confidence": avg_confidence,
        "avg_time_per_sample": avg_time,
        "resolution_distribution": dict(resolutions),
        "per_code": per_code,
    }
    return metrics


def print_report(metrics: dict, baseline_metrics: dict = None):
    """Print evaluation report with optional baseline comparison."""
    print("\n" + "=" * 60)
    print("GAVEL PIPELINE — EVALUATION REPORT")
    print("=" * 60)
    print(f"  Samples:          {metrics['n_samples']}")
    print(f"  Top-1 Accuracy:   {metrics['top1_accuracy']:.3f}", end="")
    if baseline_metrics:
        delta = metrics['top1_accuracy'] - baseline_metrics.get('top1_accuracy', 0)
        print(f"  (baseline: {baseline_metrics['top1_accuracy']:.3f}, Δ={delta:+.3f})")
    else:
        print()

    print(f"  Top-3 Accuracy:   {metrics['top3_accuracy']:.3f}", end="")
    if baseline_metrics:
        delta = metrics['top3_accuracy'] - baseline_metrics.get('top3_accuracy', 0)
        print(f"  (baseline: {baseline_metrics['top3_accuracy']:.3f}, Δ={delta:+.3f})")
    else:
        print()

    print(f"  Macro-F1:         {metrics['macro_f1']:.3f}", end="")
    if baseline_metrics:
        delta = metrics['macro_f1'] - baseline_metrics.get('macro_f1', 0)
        print(f"  (baseline: {baseline_metrics['macro_f1']:.3f}, Δ={delta:+.3f})")
    else:
        print()

    print(f"  Avg Confidence:   {metrics['avg_confidence']:.3f}")
    print(f"  Avg Time/Sample:  {metrics['avg_time_per_sample']:.1f}s")

    print(f"\n  Resolution Distribution:")
    for res, count in sorted(metrics["resolution_distribution"].items()):
        print(f"    {res:15s}: {count}")

    print(f"\n  Per-Code Breakdown:")
    print(f"  {'Code':>6s}  {'Prec':>6s}  {'Recall':>6s}  {'F1':>6s}")
    print(f"  {'----':>6s}  {'----':>6s}  {'------':>6s}  {'--':>6s}")
    for code in sorted(metrics["per_code"].keys()):
        d = metrics["per_code"][code]
        print(f"  {code:>6d}  {d['precision']:>6.3f}  {d['recall']:>6.3f}  {d['f1']:>6.3f}")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="GAVEL Pipeline")
    parser.add_argument("--n-test", type=int, default=None,
                        help="Number of test cases (default: all)")
    parser.add_argument("--sample-idx", type=int, default=None,
                        help="Run a single sample by index")
    parser.add_argument("--quiet", action="store_true",
                        help="Suppress per-sample output")
    args = parser.parse_args()

    print("=" * 60)
    print("GAVEL: Grounded Adversarial Verification with Evidence Locking")
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Proposer model: {config.PROPOSER_MODEL}")
    print(f"  Critique model: {config.CRITIQUE_MODEL}")
    print("=" * 60)

    test_data = load_test_data(args.n_test)
    print(f"Loaded {len(test_data)} test cases")

    if args.sample_idx is not None:
        # Single sample mode
        sample = test_data[args.sample_idx]
        result = run_single(sample, args.sample_idx, verbose=True)
        # Save single result
        out_path = os.path.join(config.OUTPUT_DIR, f"single_result_{args.sample_idx}.json")
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2, default=str)
        print(f"\nSaved to {out_path}")
        return

    # Batch mode
    results = run_batch(test_data, verbose=not args.quiet)

    # Evaluate
    metrics = evaluate(results)

    # Load RP1 baseline for comparison
    baseline_metrics = None
    baseline_path = os.path.join(config.RP1_DIR, "intermediate_outputs.json")
    if os.path.exists(baseline_path):
        with open(baseline_path, "r") as f:
            baseline_data = json.load(f)
        if "metrics" in baseline_data:
            bm = baseline_data["metrics"]
            baseline_metrics = {
                "top1_accuracy": bm.get("top1_accuracy", 0),
                "top3_accuracy": bm.get("top3_accuracy", 0),
                "macro_f1": bm.get("macro_f1", 0),
            }

    print_report(metrics, baseline_metrics)

    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output = {
        "timestamp": timestamp,
        "config": {
            "proposer_model": config.PROPOSER_MODEL,
            "critique_model": config.CRITIQUE_MODEL,
            "n_samples": len(test_data),
        },
        "metrics": metrics,
        "baseline_metrics": baseline_metrics,
        "results": results,
    }

    out_path = os.path.join(config.OUTPUT_DIR, f"gavel_results_{timestamp}.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\nResults saved to {out_path}")

    # Also save a latest symlink
    latest_path = os.path.join(config.OUTPUT_DIR, "latest_results.json")
    with open(latest_path, "w") as f:
        json.dump(output, f, indent=2, default=str)


if __name__ == "__main__":
    main()
