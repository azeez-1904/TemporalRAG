"""
TemporalRetriever — four retrieval strategies for TemporalRAG.

  retrieve_current:         latest version chunks only
  retrieve_at_time:         version valid at a given date
  retrieve_across_versions: all versions of one document
  retrieve_changed_chunks:  chunks that differ between two versions
"""

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

import numpy as np

from core.document_store import Chunk, DocumentStore, _parse_date
from core.temporal_embedder import TemporalEmbedder

logger = logging.getLogger(__name__)


@dataclass
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    version_id: str
    timestamp: datetime
    content: str
    similarity_score: float
    is_superseded: bool
    superseded_by_version: Optional[str] = None


@dataclass
class ChangedChunk:
    doc_id: str
    version_id_old: str
    version_id_new: str
    old_content: Optional[str]
    new_content: Optional[str]
    change_type: str           # "added" | "removed" | "modified"
    similarity: float


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _l2_normalize(vecs: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return vecs / norms


class TemporalRetriever:
    def __init__(self, store: DocumentStore, embedder: TemporalEmbedder) -> None:
        self.store = store
        self.embedder = embedder

    # ─── 1. Current retrieval ─────────────────────────────────────────────────

    def retrieve_current(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Standard RAG: retrieve from latest versions only."""
        q_emb = self.embedder.embed_query(query)
        docs = self.store.list_docs()

        candidates: list[tuple[Chunk, np.ndarray, bool, Optional[str]]] = []
        for doc_id in docs:
            latest = self.store.get_latest(doc_id)
            if not latest:
                continue
            chunks = self.store.get_chunks(doc_id, latest.version_id)
            for chunk in chunks:
                emb = self.store.get_embedding(chunk.chunk_id)
                if emb is None:
                    continue
                candidates.append((chunk, emb, False, None))

        return self._rank(q_emb, candidates, top_k)

    # ─── 2. Point-in-time retrieval ──────────────────────────────────────────

    def retrieve_at_time(
        self, query: str, target_date: str, top_k: int = 5
    ) -> list[RetrievedChunk]:
        """Return chunks from the version of each doc valid at target_date."""
        ts = _parse_date(target_date)
        q_emb = self.embedder.embed_query(
            query, temporal_context=f"as of {ts.strftime('%Y-%m-%d')}"
        )
        docs = self.store.list_docs()

        candidates = []
        for doc_id in docs:
            ver = self.store.get_at_time(doc_id, target_date)
            if not ver:
                continue
            is_superseded = ver.superseded_by is not None
            chunks = self.store.get_chunks(doc_id, ver.version_id)
            for chunk in chunks:
                emb = self.store.get_embedding(chunk.chunk_id)
                if emb is None:
                    continue
                candidates.append((chunk, emb, is_superseded, ver.superseded_by))

        return self._rank(q_emb, candidates, top_k)

    # ─── 3. Cross-version retrieval ──────────────────────────────────────────

    def retrieve_across_versions(
        self, query: str, doc_id: str, top_k: int = 3
    ) -> list[RetrievedChunk]:
        """Return the best matching chunk from each version of a document."""
        q_emb = self.embedder.embed_query(query)
        versions = self.store.get_all_versions(doc_id)

        results = []
        for ver in versions:
            is_superseded = ver.superseded_by is not None
            chunks = self.store.get_chunks(doc_id, ver.version_id)
            best_chunk = None
            best_score = -1.0
            best_emb = None

            for chunk in chunks:
                emb = self.store.get_embedding(chunk.chunk_id)
                if emb is None:
                    continue
                score = _cosine_similarity(q_emb, emb)
                if score > best_score:
                    best_score = score
                    best_chunk = chunk
                    best_emb = emb

            if best_chunk:
                results.append(RetrievedChunk(
                    chunk_id=best_chunk.chunk_id,
                    doc_id=doc_id,
                    version_id=ver.version_id,
                    timestamp=ver.timestamp,
                    content=best_chunk.content,
                    similarity_score=round(best_score, 4),
                    is_superseded=is_superseded,
                    superseded_by_version=ver.superseded_by,
                ))

        results.sort(key=lambda r: r.similarity_score, reverse=True)
        return results[:top_k]

    # ─── 4. Changed chunks ───────────────────────────────────────────────────

    def retrieve_changed_chunks(
        self, doc_id: str, v1_id: str, v2_id: str
    ) -> list[ChangedChunk]:
        """Return chunks that differ between two versions using embedding similarity."""
        UNCHANGED_THRESH = 0.85
        MODIFIED_THRESH = 0.50

        v1_chunks = self.store.get_chunks(doc_id, v1_id)
        v2_chunks = self.store.get_chunks(doc_id, v2_id)

        v1_embs = {}
        for c in v1_chunks:
            emb = self.store.get_embedding(c.chunk_id)
            if emb is not None:
                v1_embs[c.chunk_id] = (c, emb)

        v2_embs = {}
        for c in v2_chunks:
            emb = self.store.get_embedding(c.chunk_id)
            if emb is not None:
                v2_embs[c.chunk_id] = (c, emb)

        if not v1_embs or not v2_embs:
            return []

        v1_vecs = np.stack([e for _, e in v1_embs.values()])  # (N1, D)
        v2_vecs = np.stack([e for _, e in v2_embs.values()])  # (N2, D)
        v1_keys = list(v1_embs.keys())
        v2_keys = list(v2_embs.keys())

        # Similarity matrix (N2, N1)
        v1_norm = _l2_normalize(v1_vecs)
        v2_norm = _l2_normalize(v2_vecs)
        sim_matrix = v2_norm @ v1_norm.T  # (N2, N1)

        changed = []
        matched_v1 = set()

        for j, v2_key in enumerate(v2_keys):
            v2_chunk = v2_embs[v2_key][0]
            best_i = int(np.argmax(sim_matrix[j]))
            best_sim = float(sim_matrix[j, best_i])
            v1_key = v1_keys[best_i]
            v1_chunk = v1_embs[v1_key][0]

            if best_sim >= UNCHANGED_THRESH:
                matched_v1.add(v1_key)
                # unchanged — skip
            elif best_sim >= MODIFIED_THRESH:
                matched_v1.add(v1_key)
                changed.append(ChangedChunk(
                    doc_id=doc_id,
                    version_id_old=v1_id,
                    version_id_new=v2_id,
                    old_content=v1_chunk.content,
                    new_content=v2_chunk.content,
                    change_type="modified",
                    similarity=round(best_sim, 4),
                ))
            else:
                changed.append(ChangedChunk(
                    doc_id=doc_id,
                    version_id_old=v1_id,
                    version_id_new=v2_id,
                    old_content=None,
                    new_content=v2_chunk.content,
                    change_type="added",
                    similarity=round(best_sim, 4),
                ))

        # Chunks in v1 not matched → removed
        for v1_key in v1_keys:
            if v1_key not in matched_v1:
                v1_chunk = v1_embs[v1_key][0]
                changed.append(ChangedChunk(
                    doc_id=doc_id,
                    version_id_old=v1_id,
                    version_id_new=v2_id,
                    old_content=v1_chunk.content,
                    new_content=None,
                    change_type="removed",
                    similarity=0.0,
                ))

        return changed

    # ─── Shared ranking ──────────────────────────────────────────────────────

    def _rank(
        self,
        q_emb: np.ndarray,
        candidates: list[tuple[Chunk, np.ndarray, bool, Optional[str]]],
        top_k: int,
    ) -> list[RetrievedChunk]:
        if not candidates:
            return []

        vecs = np.stack([e for _, e, _, _ in candidates])
        q_norm = q_emb / (np.linalg.norm(q_emb) + 1e-9)
        vecs_norm = _l2_normalize(vecs)
        scores = vecs_norm @ q_norm  # (N,)

        k = min(top_k, len(candidates))
        top_idx = np.argpartition(scores, -k)[-k:]
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]

        results = []
        for idx in top_idx:
            chunk, _, is_superseded, superseded_by = candidates[idx]
            results.append(RetrievedChunk(
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                version_id=chunk.version_id,
                timestamp=chunk.timestamp,
                content=chunk.content,
                similarity_score=round(float(scores[idx]), 4),
                is_superseded=is_superseded,
                superseded_by_version=superseded_by,
            ))
        return results
