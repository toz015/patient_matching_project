#!/usr/bin/env python3
"""
Pipeline Runner — orchestrates all steps of Part I screening.

Usage:
    python run_pipeline.py [--n_patients 50] [--seed 42] [--model gpt-4o] [--skip-llm]
"""

import argparse
import json
import subprocess
import sys
import os


def run_step(description, cmd):
    """Run a pipeline step and print its output."""
    print(f"\n{'='*60}")
    print(f"  {description}")
    print(f"{'='*60}\n")
    result = subprocess.run(
        [sys.executable] + cmd,
        capture_output=False,
    )
    if result.returncode != 0:
        print(f"\nERROR: {description} failed with exit code {result.returncode}")
        sys.exit(1)
    print()


def print_summary():
    """Print final summary with ranked patient table."""
    results_path = os.path.join("output", "screening_results.json")
    if not os.path.exists(results_path):
        return

    with open(results_path, "r") as f:
        results = json.load(f)

    # Sort: eligible first, then by score descending
    results.sort(key=lambda r: (
        r["final_decision"] == "ELIGIBLE",
        r["llm_screening"]["total_score"],
    ), reverse=True)

    print(f"\n{'='*60}")
    print("  RANKED PATIENT LIST")
    print(f"{'='*60}\n")

    print(f"{'Rank':<6} {'PatientID':<14} {'Score':<8} {'Decision':<12} {'Confidence':<12}")
    print("-" * 52)

    for rank, r in enumerate(results, 1):
        print(f"{rank:<6} {r['patient_id']:<14} {r['llm_screening']['total_score']:<8.1f} {r['final_decision']:<12} {r['confidence']:<12}")

    eligible = sum(1 for r in results if r["final_decision"] == "ELIGIBLE")
    print(f"\nTotal: {len(results)} screened, {eligible} eligible")


def main():
    parser = argparse.ArgumentParser(description="Run the full Part I screening pipeline.")
    parser.add_argument("--n_patients", type=int, default=50, help="Number of patients to generate (default: 50)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--model", default="gpt-4o", help="LLM model for Step 3 (default: gpt-4o)")
    parser.add_argument("--skip-llm", action="store_true", help="Skip Step 3 (LLM screening)")
    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("  PART I: HISTORICAL PATIENT SCREENING PIPELINE")
    print("=" * 60)

    # Step 0: Generate data
    run_step(
        "Step 0: Generating synthetic EHR records",
        ["patient_record_generation.py", "--n_patients", str(args.n_patients), "--seed", str(args.seed)],
    )

    # Step 1: Clean and consolidate
    run_step(
        "Step 1: Cleaning and consolidating patient records",
        ["data_cleaning.py"],
    )

    # Step 2: Structured filtering
    run_step(
        "Step 2: Rule-based structured filtering",
        ["structured_filter.py"],
    )

    # Step 3: LLM screening
    if args.skip_llm:
        print("\n[Skipping Step 3: LLM screening (--skip-llm)]")
    else:
        run_step(
            "Step 3: Reverse TrialGPT LLM screening",
            ["reverse_trialgpt.py", "--model", args.model],
        )
        print_summary()

    # Final funnel summary
    print(f"\n{'='*60}")
    print("  PIPELINE COMPLETE — FUNNEL SUMMARY")
    print(f"{'='*60}\n")

    records = json.load(open(os.path.join("output", "synthetic_records.json")))
    cleaned = json.load(open(os.path.join("output", "cleaned_patients.json")))
    candidates = json.load(open(os.path.join("output", "filtered_candidates.json")))

    n_records = len(records)
    n_patients = len(cleaned)
    n_candidates = len(candidates)

    print(f"Step 0: Generated {n_records} records for {n_patients} patients")
    print(f"Step 1: Consolidated into {n_patients} patient profiles")
    print(f"Step 2: Structured filter: {n_patients} -> {n_candidates} candidates ({n_patients - n_candidates} excluded)")

    if not args.skip_llm and os.path.exists(os.path.join("output", "screening_results.json")):
        results = json.load(open(os.path.join("output", "screening_results.json")))
        n_eligible = sum(1 for r in results if r["final_decision"] == "ELIGIBLE")
        print(f"Step 3: LLM screening: {n_candidates} -> {n_eligible} eligible patients")

    print()


if __name__ == "__main__":
    main()
