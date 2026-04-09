#!/usr/bin/env python3
"""
run_pipeline.py
===============
Runs all steps in sequence:
1. Fetch data from GitHub repo
2. Generate synthetic test cases (if needed)
3. Build FAISS index over training summaries
4. Load DRG guidelines
5. Run predictions on test set
6. Evaluate and print results

Usage:
    python run_pipeline.py                 # full run
    python run_pipeline.py --skip-synth    # skip synthetic data gen (use existing)
    python run_pipeline.py --n-test 10     # only predict on 10 test samples
"""
import os
import sys
import json
import argparse
import time

# make sure we can import from project root
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

import config


def step1_fetch_data():
    print("\n>>> STEP 1: fetching data from repo\n")
    from data.fetch_repo_data import fetch_all
    fetch_all(config.DATA_DIR)


def step2_synthetic_test(skip=False):
    print("\n>>> STEP 2: synthetic test data\n")
    if skip and os.path.exists(config.SYNTHETIC_TEST):
        with open(config.SYNTHETIC_TEST) as f:
            samples = json.load(f)
        print(f"using existing synthetic test set ({len(samples)} samples)")
        return samples

    from data.synthetic_testgen import generate_synthetic_test
    samples = generate_synthetic_test()
    return samples


def step3_build_index():
    print("\n>>> STEP 3: building FAISS index\n")
    from rag.embedder import build_or_load
    index, metadata = build_or_load()
    return index, metadata


def step4_load_guidelines():
    print("\n>>> STEP 4: loading DRG guidelines\n")
    from guidelines.guideline_gen import load_existing_guidelines
    guidelines = load_existing_guidelines()
    return guidelines


def step5_predict(test_samples, guidelines, n_test=None):
    print("\n>>> STEP 5: running predictions\n")
    from rag.retriever import DynamicRetriever
    from pipeline.predictor import predict_batch

    retriever = DynamicRetriever()

    if n_test is not None:
        test_samples = test_samples[:n_test]

    print(f"predicting on {len(test_samples)} test samples...")
    print(f"using {config.N_SHOTS} dynamic in-context examples per sample")
    print(f"model: {config.MODEL_PREDICT}")
    print()

    t0 = time.time()
    results = predict_batch(test_samples, retriever, guidelines)
    elapsed = time.time() - t0

    print(f"\nprediction done in {elapsed:.1f}s ({elapsed/len(test_samples):.1f}s per sample)")
    return results


def step6_evaluate(results):
    print("\n>>> STEP 6: evaluation\n")
    from pipeline.evaluator import full_report
    metrics = full_report(results)
    return metrics


def main():
    parser = argparse.ArgumentParser(description="DRG code prediction pipeline")
    parser.add_argument("--skip-synth", action="store_true",
                       help="skip synthetic data generation, use existing file")
    parser.add_argument("--n-test", type=int, default=None,
                       help="limit number of test samples (for quick runs)")
    parser.add_argument("--skip-fetch", action="store_true",
                       help="skip downloading data files")
    args = parser.parse_args()

    print("=" * 60)
    print("DRG CODE PREDICTION PIPELINE")
    print("Replicating Feng (2025) with Gemini 2.5 Flash + RAG")
    print("=" * 60)

    # step 1
    if not args.skip_fetch:
        step1_fetch_data()
    else:
        print("\n>>> STEP 1: skipping data fetch\n")

    # step 2
    test_samples = step2_synthetic_test(skip=args.skip_synth)

    # step 3
    step3_build_index()

    # step 4
    guidelines = step4_load_guidelines()

    # step 5
    results = step5_predict(test_samples, guidelines, n_test=args.n_test)

    # step 6
    metrics = step6_evaluate(results)

    # save results (compact — no prompts)
    output = {
        "metrics": {
            "top1_accuracy": metrics["top1_accuracy"],
            "top3_accuracy": metrics["top3_accuracy"],
            "macro_f1": metrics["macro_f1"],
        },
        "predictions": [
            {
                "true_code": r["true_code"],
                "predicted_codes": r["predicted_codes"],
                "discharge_summary": r["discharge_summary"],
                "n_similar_retrieved": r["n_similar_retrieved"],
            }
            for r in results
        ],
    }
    out_path = os.path.join(PROJECT_ROOT, "results.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nresults saved to {out_path}")

    # save full intermediate log (prompts + raw responses)
    intermediate = []
    for i, r in enumerate(results):
        intermediate.append({
            "sample_index": i + 1,
            "true_drg_code": r["true_code"],
            "predicted_codes": r["predicted_codes"],
            "top1_correct": (r["predicted_codes"][0] == r["true_code"]) if r["predicted_codes"] else False,
            "discharge_summary_snippet": r["discharge_summary"],
            "n_rag_examples_retrieved": r["n_similar_retrieved"],
            "system_prompt": r.get("system_prompt", ""),
            "user_prompt": r.get("user_prompt", ""),
            "raw_model_response": r.get("raw_model_response", ""),
        })

    log_output = {
        "run_info": {
            "model": config.MODEL_PREDICT,
            "n_samples": len(results),
            "n_shots_per_sample": config.N_SHOTS,
            "top_k_predict": config.TOP_K_PREDICT,
            "embedding_model": config.EMBEDDING_MODEL,
            "temperature": 0.1,
        },
        "metrics": output["metrics"],
        "samples": intermediate,
    }
    log_path = os.path.join(PROJECT_ROOT, "intermediate_outputs.json")
    with open(log_path, "w") as f:
        json.dump(log_output, f, indent=2, ensure_ascii=False)
    print(f"intermediate prompts/outputs saved to {log_path}")


if __name__ == "__main__":
    main()
