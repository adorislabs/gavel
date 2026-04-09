"""Quick validation of M0+M3 on all 50 samples."""
import json
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from m0_extractor import extract_facts, build_evidence_map
from m3_logic_engine import evaluate_rules, get_proved_codes

with open(os.path.join(os.path.dirname(__file__), '..', 'baseline', 'data', 'synthetic_test.json')) as f:
    tests = json.load(f)

correct_top1 = 0
correct_recall = 0
misses = []

for i, t in enumerate(tests):
    facts = extract_facts(t['discharge_summary'])
    ev = build_evidence_map(facts)
    verdicts = evaluate_rules(ev)
    proved = get_proved_codes(verdicts)
    true_code = t['drg_code']

    if true_code in proved:
        correct_recall += 1
        if proved[0] == true_code:
            correct_top1 += 1
        else:
            print(f"  ~ Sample {i}: true={true_code}, proved={proved} (true in proved but not #1)")
    else:
        misses.append(i)
        print(f"  X Sample {i}: true={true_code}, proved={proved}, mcc={ev['has_mcc']}, cc={ev['has_cc']}")

n = len(tests)
print(f"\nM0+M3 Results ({n} samples):")
print(f"  Top-1 (M3 proves correct code first): {correct_top1}/{n} = {correct_top1/n:.1%}")
print(f"  Recall (true code in proved set):      {correct_recall}/{n} = {correct_recall/n:.1%}")
print(f"  Misses: {len(misses)} — indices {misses}")
