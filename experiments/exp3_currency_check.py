#!/usr/bin/env python3
"""
Experiment 3: Currency Checking

Research question: Can the system correctly identify when retrieved information
is outdated?

For each document, takes v1 chunks and checks whether TemporalRAG correctly
warns that content is superseded (vs baseline which gives no warning).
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
from core.temporal_generator import TemporalGenerator
from core.temporal_retriever import RetrievedChunk, TemporalRetriever
from evaluation.metrics import aggregate_metrics

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

BASE = Path(__file__).parent.parent
RESULTS_FILE = BASE / "results" / "exp3_currency.json"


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
    print("Experiment 3: Currency Checking")
    print("=" * 60)

    store = DocumentStore()
    embedder = TemporalEmbedder(store)
    retriever = TemporalRetriever(store, embedder)
    generator = TemporalGenerator()
    analyzer = ChangeAnalyzer(store, embedder)

    stats = store.stats()
    print(f"Store: {stats}")

    docs = store.list_docs()
    vram_pre = get_vram()
    print(f"VRAM before experiment: {vram_pre}")
    t_start = time.perf_counter()

    results = []
    tp_count = 0   # v1 chunk correctly flagged as outdated
    fp_count = 0   # latest chunk incorrectly flagged as outdated
    tn_count = 0   # latest chunk correctly not flagged
    fn_count = 0   # v1 chunk not flagged (missed)

    for doc_id in docs:
        versions = store.get_all_versions(doc_id)
        if len(versions) < 2:
            continue

        v1 = versions[0]
        latest = store.get_latest(doc_id)

        if not latest or v1.version_id == latest.version_id:
            continue  # only 1 version

        v1_chunks = store.get_chunks(doc_id, v1.version_id)
        latest_chunks = store.get_chunks(doc_id, latest.version_id)

        if not v1_chunks or not latest_chunks:
            continue

        # Test a sample chunk from v1 (should be flagged as outdated)
        test_chunk_old = v1_chunks[0]
        test_chunk_new = latest_chunks[0]
        print(f"\n{doc_id}: v1={v1.version_id} latest={latest.version_id}")

        # ── TemporalRAG currency check for OLD chunk ───────────────────────
        try:
            superseded_by = analyzer.find_superseded_content(
                test_chunk_old.content, doc_id, threshold=0.80
            )
            is_flagged_old = superseded_by is not None
            old_chunk_retrieved = RetrievedChunk(
                chunk_id=test_chunk_old.chunk_id,
                doc_id=doc_id,
                version_id=v1.version_id,
                timestamp=v1.timestamp,
                content=test_chunk_old.content,
                similarity_score=1.0,
                is_superseded=True,
                superseded_by_version=latest.version_id,
            )

            currency_result_old = generator.generate_currency_check(
                query=f"Is the {v1.version_id} policy still current?",
                chunk=old_chunk_retrieved,
                latest_version=latest.version_id,
            )

            # Ground truth: v1 chunk IS superseded → flagging = TP, not flagging = FN
            if is_flagged_old:
                tp_count += 1
            else:
                fn_count += 1

            record_old = {
                "doc_id": doc_id,
                "chunk_type": "superseded",
                "version_id": v1.version_id,
                "ground_truth_is_outdated": True,
                "temporal_rag_flagged_outdated": is_flagged_old,
                "correct": is_flagged_old,
                "currency_answer": currency_result_old.answer[:200],
                "supersession_warning": currency_result_old.supersession_warning,
            }
            results.append(record_old)
            print(f"  OLD chunk: flagged={is_flagged_old} (TP expected) → {'✓' if is_flagged_old else '✗'}")
        except Exception as e:
            logger.error("Currency check error (old) for %s: %s", doc_id, e)

        # ── TemporalRAG currency check for CURRENT chunk ──────────────────
        try:
            superseded_by_new = analyzer.find_superseded_content(
                test_chunk_new.content, doc_id, threshold=0.80
            )
            is_flagged_new = superseded_by_new is not None
            new_chunk_retrieved = RetrievedChunk(
                chunk_id=test_chunk_new.chunk_id,
                doc_id=doc_id,
                version_id=latest.version_id,
                timestamp=latest.timestamp,
                content=test_chunk_new.content,
                similarity_score=1.0,
                is_superseded=False,
                superseded_by_version=None,
            )

            currency_result_new = generator.generate_currency_check(
                query=f"Is the current policy in this document accurate?",
                chunk=new_chunk_retrieved,
                latest_version=latest.version_id,
            )

            # Ground truth: latest chunk is NOT superseded → flagging = FP, not flagging = TN
            if is_flagged_new:
                fp_count += 1
            else:
                tn_count += 1

            record_new = {
                "doc_id": doc_id,
                "chunk_type": "current",
                "version_id": latest.version_id,
                "ground_truth_is_outdated": False,
                "temporal_rag_flagged_outdated": is_flagged_new,
                "correct": not is_flagged_new,
                "currency_answer": currency_result_new.answer[:200],
            }
            results.append(record_new)
            print(f"  NEW chunk: flagged={is_flagged_new} (TN expected) → {'✓' if not is_flagged_new else '✗'}")
        except Exception as e:
            logger.error("Currency check error (new) for %s: %s", doc_id, e)

    vram_post = get_vram()
    elapsed = time.perf_counter() - t_start

    # ── Compute metrics ───────────────────────────────────────────────────
    total_positives = tp_count + fn_count
    total_negatives = tn_count + fp_count

    true_positive_rate = tp_count / max(total_positives, 1)  # recall
    false_positive_rate = fp_count / max(total_negatives, 1)
    precision = tp_count / max(tp_count + fp_count, 1)
    f1 = 2 * precision * true_positive_rate / max(precision + true_positive_rate, 1e-9)
    accuracy = (tp_count + tn_count) / max(len(results), 1)

    summary = {
        "n_docs_evaluated": len(docs),
        "n_checks": len(results),
        "elapsed_s": round(elapsed, 2),
        "tp": tp_count,
        "fp": fp_count,
        "tn": tn_count,
        "fn": fn_count,
        "true_positive_rate": round(true_positive_rate, 4),
        "false_positive_rate": round(false_positive_rate, 4),
        "precision": round(precision, 4),
        "recall": round(true_positive_rate, 4),
        "f1": round(f1, 4),
        "accuracy": round(accuracy, 4),
    }

    output = {
        "experiment": "exp3_currency_check",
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
    print(f"Checks performed:        {len(results)}")
    print(f"True Positive Rate:      {true_positive_rate:.3f}  (correctly flagged outdated)")
    print(f"False Positive Rate:     {false_positive_rate:.3f} (incorrectly flagged current)")
    print(f"Precision:               {precision:.3f}")
    print(f"F1 Score:                {f1:.3f}")
    print(f"Overall Accuracy:        {accuracy:.3f}")


if __name__ == "__main__":
    run_experiment()
