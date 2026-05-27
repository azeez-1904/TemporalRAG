#!/usr/bin/env python3
"""
Experiment 1: Point-in-Time Retrieval

Research question: Can TemporalRAG retrieve information from the correct
historical version when a user specifies a past date?

Compares TemporalRAG (point-in-time retrieval) vs standard RAG baseline
(always retrieves from latest version) on POINT_IN_TIME queries.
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
from core.document_store import DocumentStore, _parse_date
from core.query_parser import QueryParser
from core.temporal_embedder import TemporalEmbedder
from core.temporal_generator import TemporalGenerator
from core.temporal_retriever import TemporalRetriever
from evaluation.metrics import (
    aggregate_metrics, entity_overlap, rouge_1, rouge_2,
    temporal_accuracy, version_precision_at_k,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

BASE = Path(__file__).parent.parent
RESULTS_FILE = BASE / "results" / "exp1_pointintime.json"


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
    print("Experiment 1: Point-in-Time Retrieval")
    print("=" * 60)

    # Load dataset
    dataset_file = BASE / "evaluation" / "query_dataset.json"
    if not dataset_file.exists():
        print(f"ERROR: Query dataset not found at {dataset_file}")
        print("Run: python evaluation/query_dataset.py first")
        sys.exit(1)

    dataset = json.loads(dataset_file.read_text())
    pit_queries = [q for q in dataset if q["intent"] == "point_in_time"]
    print(f"Loaded {len(pit_queries)} POINT_IN_TIME queries (out of {len(dataset)} total)")

    if not pit_queries:
        print("No POINT_IN_TIME queries found. Exiting.")
        sys.exit(1)

    # Initialize components
    store = DocumentStore()
    embedder = TemporalEmbedder(store)
    retriever = TemporalRetriever(store, embedder)
    generator = TemporalGenerator()
    parser = QueryParser()

    stats = store.stats()
    print(f"Store: {stats}")

    vram_pre = get_vram()
    print(f"VRAM before experiment: {vram_pre}")
    t_start = time.perf_counter()

    results = []

    for i, qdata in enumerate(pit_queries):
        qid = qdata["query_id"]
        query = qdata["query"]
        target_date = qdata.get("target_date")
        gt_version = qdata.get("ground_truth_version")
        gt_answer = qdata.get("ground_truth_answer", "")
        doc_id = qdata.get("doc_id")

        if not target_date or not doc_id:
            continue

        print(f"\n[{i+1}/{len(pit_queries)}] {qid}: {query[:60]}")

        record = {
            "query_id": qid,
            "query": query,
            "target_date": target_date,
            "doc_id": doc_id,
            "ground_truth_version": gt_version,
        }

        # ── TemporalRAG: point-in-time retrieval ──────────────────────────
        try:
            t0 = time.perf_counter()
            temporal_chunks = retriever.retrieve_at_time(query, target_date, top_k=3)
            retrieve_time = time.perf_counter() - t0

            temporal_versions = [c.version_id for c in temporal_chunks]
            temporal_context = " ".join(c.content for c in temporal_chunks[:2])

            temporal_t_acc = temporal_accuracy(
                temporal_versions[0] if temporal_versions else None, gt_version
            )
            temporal_vp1 = version_precision_at_k(temporal_versions, gt_version or "", 1)
            temporal_vp3 = version_precision_at_k(temporal_versions, gt_version or "", 3)
            temporal_r1 = rouge_1(temporal_context, gt_answer)
            temporal_r2 = rouge_2(temporal_context, gt_answer)
            temporal_eo = entity_overlap(temporal_context, gt_answer)

            record["temporal_rag"] = {
                "retrieved_versions": temporal_versions,
                "top_version": temporal_versions[0] if temporal_versions else None,
                "temporal_accuracy": temporal_t_acc,
                "version_precision_at_1": temporal_vp1,
                "version_precision_at_3": temporal_vp3,
                "rouge_1": round(temporal_r1, 4),
                "rouge_2": round(temporal_r2, 4),
                "entity_overlap": round(temporal_eo, 4),
                "retrieve_time_s": round(retrieve_time, 3),
                "n_chunks": len(temporal_chunks),
                "scores": [c.similarity_score for c in temporal_chunks],
            }
            print(f"  TemporalRAG: version={temporal_versions[0] if temporal_versions else 'none'} "
                  f"t_acc={temporal_t_acc} r1={temporal_r1:.3f}")
        except Exception as e:
            record["temporal_rag"] = {"error": str(e)}
            logger.error("TemporalRAG error for %s: %s", qid, e)

        # ── Baseline: standard RAG (latest version only) ──────────────────
        try:
            t0 = time.perf_counter()
            baseline_chunks = retriever.retrieve_current(query, top_k=3)
            baseline_time = time.perf_counter() - t0

            baseline_versions = [c.version_id for c in baseline_chunks]
            baseline_context = " ".join(c.content for c in baseline_chunks[:2])

            baseline_t_acc = temporal_accuracy(
                baseline_versions[0] if baseline_versions else None, gt_version
            )
            baseline_vp1 = version_precision_at_k(baseline_versions, gt_version or "", 1)
            baseline_r1 = rouge_1(baseline_context, gt_answer)
            baseline_r2 = rouge_2(baseline_context, gt_answer)
            baseline_eo = entity_overlap(baseline_context, gt_answer)

            record["baseline"] = {
                "retrieved_versions": baseline_versions,
                "top_version": baseline_versions[0] if baseline_versions else None,
                "temporal_accuracy": baseline_t_acc,
                "version_precision_at_1": baseline_vp1,
                "rouge_1": round(baseline_r1, 4),
                "rouge_2": round(baseline_r2, 4),
                "entity_overlap": round(baseline_eo, 4),
                "retrieve_time_s": round(baseline_time, 3),
            }
            print(f"  Baseline:    version={baseline_versions[0] if baseline_versions else 'none'} "
                  f"t_acc={baseline_t_acc} r1={baseline_r1:.3f}")
        except Exception as e:
            record["baseline"] = {"error": str(e)}
            logger.error("Baseline error for %s: %s", qid, e)

        results.append(record)

    vram_post = get_vram()
    elapsed = time.perf_counter() - t_start

    # ── Aggregate metrics ─────────────────────────────────────────────────
    def agg(key: str, subkey: str) -> dict:
        vals = [r[key][subkey] for r in results if key in r and subkey in r[key]
                and isinstance(r[key][subkey], (int, float))]
        return aggregate_metrics(vals)

    summary = {
        "n_queries": len(results),
        "elapsed_s": round(elapsed, 2),
        "temporal_rag": {
            "temporal_accuracy": agg("temporal_rag", "temporal_accuracy"),
            "version_precision_at_1": agg("temporal_rag", "version_precision_at_1"),
            "version_precision_at_3": agg("temporal_rag", "version_precision_at_3"),
            "rouge_1": agg("temporal_rag", "rouge_1"),
            "rouge_2": agg("temporal_rag", "rouge_2"),
            "entity_overlap": agg("temporal_rag", "entity_overlap"),
        },
        "baseline": {
            "temporal_accuracy": agg("baseline", "temporal_accuracy"),
            "version_precision_at_1": agg("baseline", "version_precision_at_1"),
            "rouge_1": agg("baseline", "rouge_1"),
            "rouge_2": agg("baseline", "rouge_2"),
            "entity_overlap": agg("baseline", "entity_overlap"),
        },
    }

    output = {
        "experiment": "exp1_point_in_time",
        "timestamp": datetime.now().isoformat(),
        "vram_pre": vram_pre,
        "vram_post": vram_post,
        "summary": summary,
        "results": results,
    }

    RESULTS_FILE.parent.mkdir(exist_ok=True)
    RESULTS_FILE.write_text(json.dumps(output, indent=2, default=str))
    print(f"\nResults saved to {RESULTS_FILE}")

    print("\n── SUMMARY ──")
    print(f"TemporalRAG temporal accuracy: {summary['temporal_rag']['temporal_accuracy']['mean']:.3f}")
    print(f"Baseline   temporal accuracy: {summary['baseline']['temporal_accuracy']['mean']:.3f}")
    print(f"TemporalRAG ROUGE-1:          {summary['temporal_rag']['rouge_1']['mean']:.3f}")
    print(f"Baseline   ROUGE-1:           {summary['baseline']['rouge_1']['mean']:.3f}")


if __name__ == "__main__":
    run_experiment()
