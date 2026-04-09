"""
evaluator.py
------------
Computes the metrics from the paper:
  - top-1 accuracy
  - top-k accuracy (any of the k predictions match true label)
  - macro-F1 (averaged across DRG codes)
"""
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def top1_accuracy(results):
    """fraction of samples where the top prediction matches true code"""
    correct = 0
    total = len(results)
    for r in results:
        preds = r["predicted_codes"]
        if preds and preds[0] == r["true_code"]:
            correct += 1
    return correct / total if total > 0 else 0.0


def topk_accuracy(results, k=3):
    """fraction of samples where the true code appears in top-k predictions"""
    correct = 0
    total = len(results)
    for r in results:
        preds = r["predicted_codes"][:k]
        if r["true_code"] in preds:
            correct += 1
    return correct / total if total > 0 else 0.0


def macro_f1(results):
    """
    macro-F1: compute F1 per DRG code, then average.
    uses top-1 prediction only.
    """
    # gather per-code stats
    tp = defaultdict(int)
    fp = defaultdict(int)
    fn = defaultdict(int)

    all_codes = set()
    for r in results:
        true = r["true_code"]
        pred = r["predicted_codes"][0] if r["predicted_codes"] else None
        all_codes.add(true)
        if pred is not None:
            all_codes.add(pred)

        if pred == true:
            tp[true] += 1
        else:
            fn[true] += 1
            if pred is not None:
                fp[pred] += 1

    # compute per-code F1
    f1_scores = []
    code_details = {}
    for code in sorted(all_codes):
        precision = tp[code] / (tp[code] + fp[code]) if (tp[code] + fp[code]) > 0 else 0
        recall = tp[code] / (tp[code] + fn[code]) if (tp[code] + fn[code]) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        f1_scores.append(f1)
        code_details[code] = {"precision": precision, "recall": recall, "f1": f1}

    macro = sum(f1_scores) / len(f1_scores) if f1_scores else 0.0

    return macro, code_details


def full_report(results):
    """print a tidy summary of all metrics"""
    acc1 = top1_accuracy(results)
    acc3 = topk_accuracy(results, k=3)
    mf1, details = macro_f1(results)

    print("\n" + "=" * 50)
    print("EVALUATION RESULTS")
    print("=" * 50)
    print(f"  samples evaluated:  {len(results)}")
    print(f"  top-1 accuracy:     {acc1:.3f}")
    print(f"  top-3 accuracy:     {acc3:.3f}")
    print(f"  macro-F1:           {mf1:.3f}")
    print()
    print("  per-code breakdown:")
    print(f"  {'code':>6s}  {'prec':>6s}  {'recall':>6s}  {'F1':>6s}")
    print(f"  {'----':>6s}  {'----':>6s}  {'------':>6s}  {'--':>6s}")
    for code in sorted(details.keys()):
        d = details[code]
        print(f"  {code:>6d}  {d['precision']:>6.3f}  {d['recall']:>6.3f}  {d['f1']:>6.3f}")
    print("=" * 50)

    return {
        "top1_accuracy": acc1,
        "top3_accuracy": acc3,
        "macro_f1": mf1,
        "per_code": details,
    }
