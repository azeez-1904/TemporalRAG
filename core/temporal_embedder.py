"""
TemporalEmbedder — nomic-embed-text with temporal metadata injection.

Prepends a temporal header to each chunk before embedding so the model
encodes version/date context into the vector. All embeddings are cached
in SQLite to avoid re-embedding on every run.
"""

import logging
import subprocess
import time
from pathlib import Path
from typing import Optional

import numpy as np
import requests

from core.document_store import DocumentStore

logger = logging.getLogger(__name__)

OLLAMA_BASE = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"
EMBED_DIM = 768
_HTTP_TIMEOUT = 120.0


def _get_vram() -> list[dict]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.free,memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            text=True,
        )
        result = []
        for line in out.strip().splitlines():
            idx, free, used, total = [x.strip() for x in line.split(",")]
            result.append({"gpu": int(idx), "free_mb": float(free),
                           "used_mb": float(used), "total_mb": float(total)})
        return result
    except Exception as e:
        return [{"error": str(e)}]


def _embed_single(text: str) -> np.ndarray:
    """Call Ollama's embedding API for one text. Returns (768,) float32 array."""
    payload = {"model": EMBED_MODEL, "prompt": text}
    r = requests.post(f"{OLLAMA_BASE}/api/embeddings", json=payload, timeout=_HTTP_TIMEOUT)
    r.raise_for_status()
    vec = r.json()["embedding"]
    return np.array(vec, dtype=np.float32)


def _temporal_header(title: Optional[str], version_id: str, timestamp: str) -> str:
    t = title or "Document"
    return f"[Document: {t} | Version: {version_id} | Date: {timestamp}]\n"


class TemporalEmbedder:
    def __init__(self, store: DocumentStore) -> None:
        self.store = store

    def embed_chunk(
        self,
        chunk_content: str,
        doc_id: str,
        version_id: str,
        timestamp: str,
        title: Optional[str] = None,
        chunk_id: Optional[str] = None,
    ) -> np.ndarray:
        """Embed a single chunk with temporal header. Caches result in SQLite."""
        if chunk_id and self.store.get_embedding(chunk_id) is not None:
            return self.store.get_embedding(chunk_id)

        header = _temporal_header(title, version_id, timestamp)
        augmented = header + chunk_content
        vec = _embed_single(augmented)

        if chunk_id:
            self.store.save_embedding(chunk_id, vec)

        return vec

    def embed_query(
        self,
        query_text: str,
        temporal_context: Optional[str] = None,
    ) -> np.ndarray:
        """Embed a query, optionally with a temporal hint prepended."""
        if temporal_context:
            text = f"[Temporal context: {temporal_context}]\n{query_text}"
        else:
            text = query_text
        return _embed_single(text)

    def embed_all_versions(self, doc_id: str) -> dict[str, int]:
        """Batch embed all versions of a document. Returns {version_id: n_chunks_embedded}."""
        versions = self.store.get_all_versions(doc_id)
        result = {}
        for ver in versions:
            if self.store.has_embeddings(doc_id, ver.version_id):
                logger.info("Embeddings already cached for %s %s", doc_id, ver.version_id)
                result[ver.version_id] = len(ver.chunks)
                continue

            logger.info("Embedding %s %s (%d chunks)...", doc_id, ver.version_id, len(ver.chunks))
            chunks = self.store.get_chunks(doc_id, ver.version_id)
            ts_str = ver.timestamp.strftime("%Y-%m-%d")
            # Get title from doc metadata
            title_row = self.store._conn.execute(
                "SELECT title FROM documents WHERE doc_id = ? AND version_id = ?",
                (doc_id, ver.version_id),
            ).fetchone()
            title = title_row["title"] if title_row and title_row["title"] else None

            count = 0
            for chunk in chunks:
                self.embed_chunk(
                    chunk_content=chunk.content,
                    doc_id=doc_id,
                    version_id=ver.version_id,
                    timestamp=ts_str,
                    title=title,
                    chunk_id=chunk.chunk_id,
                )
                count += 1

            result[ver.version_id] = count
            logger.info("Embedded %d chunks for %s %s", count, doc_id, ver.version_id)

        return result

    def embed_corpus(self, log_vram: bool = True) -> dict:
        """Embed all documents in the store. Returns summary stats."""
        docs = self.store.list_docs()
        total_chunks = 0
        skipped = 0

        if log_vram:
            vram_pre = _get_vram()
            logger.info("VRAM before corpus embedding: %s", vram_pre)

        t0 = time.perf_counter()
        for doc_id in docs:
            counts = self.embed_all_versions(doc_id)
            for ver_id, n in counts.items():
                total_chunks += n

        elapsed = time.perf_counter() - t0

        if log_vram:
            vram_post = _get_vram()
            logger.info("VRAM after corpus embedding: %s", vram_post)

        stats = self.store.stats()
        return {
            "total_chunks_embedded": stats["n_embedded"],
            "elapsed_s": round(elapsed, 2),
            "docs_processed": len(docs),
        }

    def get_cached_embedding(self, chunk_id: str) -> Optional[np.ndarray]:
        return self.store.get_embedding(chunk_id)


if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    from core.document_store import DocumentStore

    store = DocumentStore()
    embedder = TemporalEmbedder(store)

    print("Embedding corpus...")
    stats = embedder.embed_corpus()
    print(f"Done: {stats}")
    print(f"Store stats: {store.stats()}")
