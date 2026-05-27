#!/usr/bin/env python3
"""
Step 2+3: Ingest corpus into DocumentStore and embed all chunks.

Run after build_corpus.py completes.
"""

import json
import logging
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from core.document_store import DocumentStore, ingest_corpus
from core.temporal_embedder import TemporalEmbedder

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

BASE = Path(__file__).parent
CORPUS_DIR = BASE / "data" / "corpus"


def get_vram():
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


def main():
    print("=" * 60)
    print("TemporalRAG — Ingest + Embed Pipeline")
    print("=" * 60)

    if not CORPUS_DIR.exists():
        print(f"ERROR: Corpus not found at {CORPUS_DIR}")
        print("Run build_corpus.py first.")
        sys.exit(1)

    n_corpus_docs = sum(1 for d in CORPUS_DIR.iterdir() if d.is_dir())
    print(f"Corpus directory: {CORPUS_DIR} ({n_corpus_docs} doc dirs)")

    store = DocumentStore()
    pre_stats = store.stats()
    print(f"Store before ingest: {pre_stats}")

    # ── Step 1: Ingest ────────────────────────────────────────────────────
    print(f"\n[1/2] Ingesting corpus...")
    vram_pre = get_vram()
    t0 = time.perf_counter()
    n_ingested = ingest_corpus(CORPUS_DIR, store)
    ingest_time = time.perf_counter() - t0

    post_ingest = store.stats()
    print(f"Ingested {n_ingested} versions in {ingest_time:.1f}s")
    print(f"Store after ingest: {post_ingest}")

    # Print timeline for first few docs
    docs = store.list_docs()
    print(f"\nDocument overview ({len(docs)} docs):")
    for doc_id in docs[:6]:
        timeline = store.get_version_timeline(doc_id)
        title_row = store._conn.execute(
            "SELECT title, source FROM documents WHERE doc_id = ? LIMIT 1", (doc_id,)
        ).fetchone()
        title = title_row["title"][:35] if title_row else doc_id
        src = title_row["source"] if title_row else "?"
        print(f"  {doc_id} [{src:20}] {len(timeline)}v  {title}")
        for dt, vid in timeline:
            print(f"    {vid}: {dt.date()}")
    if len(docs) > 6:
        print(f"  ... and {len(docs)-6} more")

    # ── Step 2: Embed ─────────────────────────────────────────────────────
    print(f"\n[2/2] Embedding all chunks via nomic-embed-text...")
    print(f"VRAM before embedding: {vram_pre}")
    print(f"Expected: ~{post_ingest['n_chunks']} chunks × ~0.5s each = "
          f"~{post_ingest['n_chunks'] * 0.5 / 60:.0f} min")

    embedder = TemporalEmbedder(store)
    t0 = time.perf_counter()
    embed_stats = embedder.embed_corpus(log_vram=True)
    embed_time = time.perf_counter() - t0

    vram_post = get_vram()
    final_stats = store.stats()

    print(f"\nEmbedding complete in {embed_time:.1f}s ({embed_time/60:.1f} min)")
    print(f"VRAM after embedding: {vram_post}")
    print(f"Final store stats: {final_stats}")
    print(f"Chunks embedded: {final_stats['n_embedded']}/{final_stats['n_chunks']}")

    # Save summary
    summary = {
        "n_docs": len(docs),
        "n_versions": final_stats["n_versions"],
        "n_chunks": final_stats["n_chunks"],
        "n_embedded": final_stats["n_embedded"],
        "ingest_time_s": round(ingest_time, 2),
        "embed_time_s": round(embed_time, 2),
        "vram_pre": vram_pre,
        "vram_post": vram_post,
    }
    (BASE / "data" / "ingest_embed_summary.json").write_text(
        json.dumps(summary, indent=2)
    )
    print(f"\nSummary saved to data/ingest_embed_summary.json")
    print("\nReady to run evaluation/query_dataset.py next.")


if __name__ == "__main__":
    main()
