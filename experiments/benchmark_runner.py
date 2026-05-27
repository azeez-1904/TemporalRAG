#!/usr/bin/env python3
"""
Benchmark runner — orchestrates all four experiments sequentially.

Runs after corpus is built and embedded. Generates a combined results
summary for the paper.
"""

import json
import logging
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

BASE = Path(__file__).parent.parent
RESULTS_DIR = BASE / "results"


def run_script(script_path: Path) -> dict:
    print(f"\n{'='*60}")
    print(f"Running: {script_path.name}")
    print(f"{'='*60}")
    t0 = time.perf_counter()
    result = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=str(BASE),
        capture_output=False,
    )
    elapsed = time.perf_counter() - t0
    return {
        "script": script_path.name,
        "returncode": result.returncode,
        "elapsed_s": round(elapsed, 2),
        "success": result.returncode == 0,
    }


def load_result(filename: str) -> dict:
    path = RESULTS_DIR / filename
    if path.exists():
        return json.loads(path.read_text())
    return {}


def main():
    print("=" * 60)
    print("TemporalRAG Benchmark Runner")
    print(f"Started: {datetime.now().isoformat()}")
    print("=" * 60)

    experiments = [
        BASE / "experiments" / "exp1_pointintime.py",
        BASE / "experiments" / "exp2_change_detection.py",
        BASE / "experiments" / "exp3_currency_check.py",
        BASE / "experiments" / "exp4_trend_query.py",
    ]

    run_log = []
    for exp in experiments:
        if not exp.exists():
            print(f"SKIP: {exp.name} not found")
            continue
        result = run_script(exp)
        run_log.append(result)
        if not result["success"]:
            print(f"WARNING: {exp.name} failed with code {result['returncode']}")

    # Compile combined summary
    print("\n" + "=" * 60)
    print("COMBINED RESULTS SUMMARY")
    print("=" * 60)

    exp1 = load_result("exp1_pointintime.json")
    exp2 = load_result("exp2_change_detection.json")
    exp3 = load_result("exp3_currency.json")
    exp4 = load_result("exp4_trend.json")

    combined = {
        "benchmark_run": datetime.now().isoformat(),
        "run_log": run_log,
        "exp1_point_in_time": exp1.get("summary", {}),
        "exp2_change_detection": exp2.get("summary", {}),
        "exp3_currency": exp3.get("summary", {}),
        "exp4_trend": exp4.get("summary", {}),
    }

    combined_path = RESULTS_DIR / "combined_summary.json"
    combined_path.write_text(json.dumps(combined, indent=2, default=str))
    print(f"Combined summary saved to {combined_path}")

    # Print table
    print("\n── Experiment Results Table ──")
    if exp1.get("summary"):
        s = exp1["summary"]
        trag = s.get("temporal_rag", {})
        base = s.get("baseline", {})
        print(f"\nExp 1 — Point-in-Time Retrieval ({s.get('n_queries', '?')} queries)")
        print(f"  TemporalRAG  temporal_acc={trag.get('temporal_accuracy', {}).get('mean', 0):.3f}  "
              f"vp@1={trag.get('version_precision_at_1', {}).get('mean', 0):.3f}  "
              f"rouge1={trag.get('rouge_1', {}).get('mean', 0):.3f}")
        print(f"  Baseline     temporal_acc={base.get('temporal_accuracy', {}).get('mean', 0):.3f}  "
              f"vp@1={base.get('version_precision_at_1', {}).get('mean', 0):.3f}  "
              f"rouge1={base.get('rouge_1', {}).get('mean', 0):.3f}")

    if exp2.get("summary"):
        s = exp2["summary"]
        print(f"\nExp 2 — Change Detection ({s.get('n_pairs', '?')} pairs)")
        print(f"  Semantic similarity: {s.get('semantic_similarity', {}).get('mean', 0):.3f}")
        print(f"  Change magnitude:    {s.get('change_magnitude', {}).get('mean', 0):.3f}")
        print(f"  High change pairs:   {s.get('high_change_pairs', 0)}")

    if exp3.get("summary"):
        s = exp3["summary"]
        print(f"\nExp 3 — Currency Checking ({s.get('n_checks', '?')} checks)")
        print(f"  TPR (sensitivity):   {s.get('true_positive_rate', 0):.3f}")
        print(f"  FPR (specificity):   {s.get('false_positive_rate', 0):.3f}")
        print(f"  F1 Score:            {s.get('f1', 0):.3f}")
        print(f"  Accuracy:            {s.get('accuracy', 0):.3f}")

    if exp4.get("summary"):
        s = exp4["summary"]
        trag = s.get("temporal_rag", {})
        base = s.get("baseline", {})
        print(f"\nExp 4 — Trend Analysis ({s.get('n_queries', '?')} queries)")
        print(f"  TemporalRAG  rouge1={trag.get('rouge_1', {}).get('mean', 0):.3f}  "
              f"rouge2={trag.get('rouge_2', {}).get('mean', 0):.3f}")
        print(f"  Baseline     rouge1={base.get('rouge_1', {}).get('mean', 0):.3f}  "
              f"rouge2={base.get('rouge_2', {}).get('mean', 0):.3f}")
        print(f"  Improvement: {s.get('improvement_rouge_1', 0):+.3f}")

    print(f"\nAll runs complete. Total experiments: {len(run_log)}")
    success_count = sum(1 for r in run_log if r["success"])
    print(f"Successful: {success_count}/{len(run_log)}")


if __name__ == "__main__":
    main()
