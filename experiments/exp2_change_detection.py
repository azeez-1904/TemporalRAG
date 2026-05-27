#!/usr/bin/env python3
"""
Experiment 2: Change Detection

Research question: How accurately can the ChangeAnalyzer identify what
changed between document versions?

For every consecutive version pair in the corpus, runs ChangeAnalyzer.compute_diff()
and records change magnitude, semantic similarity, and LLM-generated summaries.
"""

import json
import logging
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from core.change_analyzer import ChangeAnalyzer
from core.document_store import DocumentStore
from core.temporal_embedder import TemporalEmbedder
from evaluation.metrics import aggregate_metrics

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

BASE = Path(__file__).parent.parent
RESULTS_FILE = BASE / "results" / "exp2_change_detection.json"


def get_vram() -> list[dict]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.free,memory.used,memory.total",
             "--format=csv,noheader,nounits"], text=True
        )
        result = []
        for line in out.strip().splitlines():
            idx, free, used, total = [x.strip() for x in line.split(",")]
            result.append({"gpu": int(idx), "free_mb": float(free),
                           "used_mb": float(used), "total_mb": float(total)})
        return result
    except Exception as e:
        return [{"error": str(e)}]


def run_experiment():
    print("=" * 60)
    print("Experiment 2: Change Detection")
    print("=" * 60)

    store = DocumentStore()
    embedder = TemporalEmbedder(store)
    analyzer = ChangeAnalyzer(store, embedder)

    stats = store.stats()
    print(f"Store: {stats}")

    docs = store.list_docs()
    print(f"Documents: {len(docs)}")

    # Build all consecutive version pairs
    pairs = []
    for doc_id in docs:
        versions = store.get_all_versions(doc_id)
        for i in range(len(versions) - 1):
            pairs.append((doc_id, versions[i].version_id, versions[i+1].version_id))

    print(f"Version pairs to evaluate: {len(pairs)}")

    vram_pre = get_vram()
    print(f"VRAM before experiment: {vram_pre}")
    t_start = time.perf_counter()

    results = []
    for i, (doc_id, v1_id, v2_id) in enumerate(pairs):
        print(f"\n[{i+1}/{len(pairs)}] {doc_id}: {v1_id} → {v2_id}")
        try:
            t0 = time.perf_counter()
            diff = analyzer.compute_diff(doc_id, v1_id, v2_id)
            elapsed = time.perf_counter() - t0

            record = {
                "doc_id": doc_id,
                "v1_id": v1_id,
                "v2_id": v2_id,
                "n_added": len(diff.added_chunks),
                "n_removed": len(diff.removed_chunks),
                "n_modified": len(diff.modified_chunks),
                "semantic_similarity": diff.semantic_similarity,
                "change_magnitude": diff.change_magnitude,
                "change_summary": diff.change_summary,
                "diff_time_s": round(elapsed, 3),
            }
            results.append(record)
            print(f"  sim={diff.semantic_similarity:.3f} mag={diff.change_magnitude:.3f} "
                  f"added={len(diff.added_chunks)} removed={len(diff.removed_chunks)} "
                  f"modified={len(diff.modified_chunks)}")
            print(f"  Summary: {diff.change_summary[:100]}...")
        except Exception as e:
            logger.error("Diff error for %s %s-%s: %s", doc_id, v1_id, v2_id, e)
            results.append({
                "doc_id": doc_id, "v1_id": v1_id, "v2_id": v2_id, "error": str(e)
            })

    vram_post = get_vram()
    elapsed_total = time.perf_counter() - t_start

    good = [r for r in results if "error" not in r]

    summary = {
        "n_pairs": len(pairs),
        "n_success": len(good),
        "n_error": len(results) - len(good),
        "elapsed_s": round(elapsed_total, 2),
        "semantic_similarity": aggregate_metrics([r["semantic_similarity"] for r in good]),
        "change_magnitude": aggregate_metrics([r["change_magnitude"] for r in good]),
        "n_added": aggregate_metrics([r["n_added"] for r in good]),
        "n_removed": aggregate_metrics([r["n_removed"] for r in good]),
        "n_modified": aggregate_metrics([r["n_modified"] for r in good]),

        # Categorize pairs by change level
        "high_change_pairs": len([r for r in good if r["change_magnitude"] > 0.5]),
        "medium_change_pairs": len([r for r in good if 0.2 < r["change_magnitude"] <= 0.5]),
        "low_change_pairs": len([r for r in good if r["change_magnitude"] <= 0.2]),
    }

    # Drift analysis per document
    drift_by_doc = {}
    for doc_id in docs:
        doc_pairs = [r for r in good if r["doc_id"] == doc_id]
        if doc_pairs:
            drift_by_doc[doc_id] = {
                "n_pairs": len(doc_pairs),
                "mean_drift": round(1 - sum(r["semantic_similarity"] for r in doc_pairs) / len(doc_pairs), 4),
                "total_magnitude": round(sum(r["change_magnitude"] for r in doc_pairs), 4),
            }

    output = {
        "experiment": "exp2_change_detection",
        "timestamp": datetime.now().isoformat(),
        "vram_pre": vram_pre,
        "vram_post": vram_post,
        "summary": summary,
        "drift_by_doc": drift_by_doc,
        "results": results,
    }

    RESULTS_FILE.parent.mkdir(exist_ok=True)
    RESULTS_FILE.write_text(json.dumps(output, indent=2, default=str))
    print(f"\nResults saved to {RESULTS_FILE}")

    print("\n── SUMMARY ──")
    print(f"Pairs evaluated:         {len(good)}/{len(pairs)}")
    print(f"Mean semantic similarity: {summary['semantic_similarity']['mean']:.3f}")
    print(f"Mean change magnitude:   {summary['change_magnitude']['mean']:.3f}")
    print(f"High change (>0.5):      {summary['high_change_pairs']}")
    print(f"Medium change (0.2-0.5): {summary['medium_change_pairs']}")
    print(f"Low change (<0.2):       {summary['low_change_pairs']}")


if __name__ == "__main__":
    run_experiment()
