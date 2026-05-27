#!/usr/bin/env python3
"""
Experiment 4: Trend Analysis

Research question: Can the system synthesize information across multiple versions
to answer trend questions?

Runs TREND queries, retrieves chunks from all versions, generates trend analysis,
and measures ROUGE-1, ROUGE-2, entity overlap vs ground truth.
"""

import json
import logging
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from core.document_store import DocumentStore, _parse_date
from core.temporal_embedder import TemporalEmbedder
from core.temporal_generator import TemporalGenerator
from core.temporal_retriever import TemporalRetriever
from evaluation.metrics import aggregate_metrics, entity_overlap, rouge_1, rouge_2

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

BASE = Path(__file__).parent.parent
RESULTS_FILE = BASE / "results" / "exp4_trend.json"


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
    print("Experiment 4: Trend Analysis")
    print("=" * 60)

    dataset_file = BASE / "evaluation" / "query_dataset.json"
    if not dataset_file.exists():
        print(f"ERROR: Query dataset not found at {dataset_file}")
        sys.exit(1)

    dataset = json.loads(dataset_file.read_text())
    trend_queries = [q for q in dataset if q["intent"] == "trend"]
    print(f"Loaded {len(trend_queries)} TREND queries")

    if not trend_queries:
        print("No TREND queries found. Exiting.")
        sys.exit(1)

    store = DocumentStore()
    embedder = TemporalEmbedder(store)
    retriever = TemporalRetriever(store, embedder)
    generator = TemporalGenerator()

    stats = store.stats()
    print(f"Store: {stats}")

    vram_pre = get_vram()
    print(f"VRAM before experiment: {vram_pre}")
    t_start = time.perf_counter()

    results = []

    for i, qdata in enumerate(trend_queries):
        qid = qdata["query_id"]
        query = qdata["query"]
        doc_id = qdata.get("doc_id")
        gt_answer = qdata.get("ground_truth_answer", "")

        print(f"\n[{i+1}/{len(trend_queries)}] {qid}: {query[:60]}")

        record = {
            "query_id": qid,
            "query": query,
            "doc_id": doc_id,
            "ground_truth_answer": gt_answer[:200],
        }

        # ── TemporalRAG: retrieve across all versions ──────────────────────
        try:
            t0 = time.perf_counter()
            version_chunks = retriever.retrieve_across_versions(query, doc_id, top_k=5)
            retrieve_time = time.perf_counter() - t0

            t0 = time.perf_counter()
            trend_result = generator.generate_trend_analysis(query, version_chunks)
            gen_time = time.perf_counter() - t0

            answer = trend_result.answer
            r1 = rouge_1(answer, gt_answer)
            r2 = rouge_2(answer, gt_answer)
            eo = entity_overlap(answer, gt_answer)

            record["temporal_rag"] = {
                "answer": answer[:300],
                "temporal_context": trend_result.temporal_context,
                "n_versions_used": len({c.version_id for c in version_chunks}),
                "n_chunks": len(version_chunks),
                "rouge_1": round(r1, 4),
                "rouge_2": round(r2, 4),
                "entity_overlap": round(eo, 4),
                "retrieve_time_s": round(retrieve_time, 3),
                "generation_time_s": round(gen_time, 3),
                "tok_per_sec": trend_result.tok_per_sec,
                "backend": trend_result.backend,
            }
            print(f"  TemporalRAG: r1={r1:.3f} r2={r2:.3f} eo={eo:.3f} "
                  f"n_ver={len({c.version_id for c in version_chunks})} "
                  f"gen={gen_time:.1f}s")
        except Exception as e:
            record["temporal_rag"] = {"error": str(e)}
            logger.error("TemporalRAG trend error for %s: %s", qid, e)

        # ── Baseline: single latest-version retrieval ─────────────────────
        try:
            t0 = time.perf_counter()
            baseline_chunks = retriever.retrieve_current(query, top_k=3)
            baseline_time = time.perf_counter() - t0

            baseline_context = " ".join(c.content for c in baseline_chunks[:2])
            b_r1 = rouge_1(baseline_context, gt_answer)
            b_r2 = rouge_2(baseline_context, gt_answer)
            b_eo = entity_overlap(baseline_context, gt_answer)

            record["baseline"] = {
                "n_versions_used": 1,
                "rouge_1": round(b_r1, 4),
                "rouge_2": round(b_r2, 4),
                "entity_overlap": round(b_eo, 4),
                "retrieve_time_s": round(baseline_time, 3),
            }
            print(f"  Baseline:    r1={b_r1:.3f} r2={b_r2:.3f} eo={b_eo:.3f}")
        except Exception as e:
            record["baseline"] = {"error": str(e)}
            logger.error("Baseline trend error for %s: %s", qid, e)

        results.append(record)

    vram_post = get_vram()
    elapsed = time.perf_counter() - t_start

    def agg(key: str, subkey: str) -> dict:
        vals = [r[key][subkey] for r in results if key in r and subkey in r[key]
                and isinstance(r[key][subkey], (int, float))]
        return aggregate_metrics(vals)

    summary = {
        "n_queries": len(results),
        "elapsed_s": round(elapsed, 2),
        "temporal_rag": {
            "rouge_1": agg("temporal_rag", "rouge_1"),
            "rouge_2": agg("temporal_rag", "rouge_2"),
            "entity_overlap": agg("temporal_rag", "entity_overlap"),
            "generation_time_s": agg("temporal_rag", "generation_time_s"),
        },
        "baseline": {
            "rouge_1": agg("baseline", "rouge_1"),
            "rouge_2": agg("baseline", "rouge_2"),
            "entity_overlap": agg("baseline", "entity_overlap"),
        },
    }

    # Improvement over baseline
    t_r1 = summary["temporal_rag"]["rouge_1"]["mean"]
    b_r1 = summary["baseline"]["rouge_1"]["mean"]
    summary["improvement_rouge_1"] = round(t_r1 - b_r1, 4)

    output = {
        "experiment": "exp4_trend_analysis",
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
    print(f"Queries evaluated:      {len(results)}")
    print(f"TemporalRAG ROUGE-1:    {t_r1:.3f}")
    print(f"Baseline ROUGE-1:       {b_r1:.3f}")
    print(f"Improvement:            {summary['improvement_rouge_1']:+.3f}")
    print(f"TemporalRAG ROUGE-2:    {summary['temporal_rag']['rouge_2']['mean']:.3f}")
    print(f"TemporalRAG Ent.Overlap:{summary['temporal_rag']['entity_overlap']['mean']:.3f}")


if __name__ == "__main__":
    run_experiment()
