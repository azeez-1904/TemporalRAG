"""
ChangeAnalyzer — semantic diff engine for TemporalRAG.

Core novel contribution: computes what changed between document versions using
embedding-space comparison, then generates plain English summaries via phi3:mini.
"""

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import requests

from core.document_store import DocumentStore, _parse_date
from core.temporal_embedder import TemporalEmbedder
from core.temporal_retriever import ChangedChunk

logger = logging.getLogger(__name__)

OLLAMA_BASE = "http://localhost:11434"
UNCHANGED_THRESH = 0.85
MODIFIED_THRESH = 0.50


def _ollama_generate(prompt: str, model: str = "phi3:mini", max_tokens: int = 400) -> str:
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"num_predict": max_tokens, "temperature": 0.3},
    }
    r = requests.post(f"{OLLAMA_BASE}/api/generate", json=payload, timeout=300)
    r.raise_for_status()
    return r.json()["response"].strip()


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _l2_normalize(vecs: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return vecs / norms


@dataclass
class SemanticDiff:
    doc_id: str
    v1_id: str
    v2_id: str
    added_chunks: list[str] = field(default_factory=list)
    removed_chunks: list[str] = field(default_factory=list)
    modified_chunks: list[tuple[str, str]] = field(default_factory=list)
    semantic_similarity: float = 0.0
    change_magnitude: float = 0.0
    change_summary: str = ""


class ChangeAnalyzer:
    def __init__(self, store: DocumentStore, embedder: TemporalEmbedder) -> None:
        self.store = store
        self.embedder = embedder

    # ─── Main diff ────────────────────────────────────────────────────────────

    def compute_diff(self, doc_id: str, v1_id: str, v2_id: str) -> SemanticDiff:
        """Compute semantic diff between two versions of a document."""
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
            return SemanticDiff(
                doc_id=doc_id, v1_id=v1_id, v2_id=v2_id,
                change_summary="Insufficient embeddings for diff.",
            )

        v1_keys = list(v1_embs.keys())
        v2_keys = list(v2_embs.keys())
        v1_vecs = np.stack([v1_embs[k][1] for k in v1_keys])
        v2_vecs = np.stack([v2_embs[k][1] for k in v2_keys])

        # Pairwise similarity (N2, N1)
        v1_norm = _l2_normalize(v1_vecs)
        v2_norm = _l2_normalize(v2_vecs)
        sim_matrix = v2_norm @ v1_norm.T

        added = []
        removed = []
        modified = []
        matched_v1 = set()

        for j, v2_key in enumerate(v2_keys):
            v2_chunk = v2_embs[v2_key][0]
            best_i = int(np.argmax(sim_matrix[j]))
            best_sim = float(sim_matrix[j, best_i])
            v1_key = v1_keys[best_i]
            v1_chunk = v1_embs[v1_key][0]

            if best_sim >= UNCHANGED_THRESH:
                matched_v1.add(v1_key)
            elif best_sim >= MODIFIED_THRESH:
                matched_v1.add(v1_key)
                modified.append((v1_chunk.content, v2_chunk.content))
            else:
                added.append(v2_chunk.content)

        for v1_key in v1_keys:
            if v1_key not in matched_v1:
                removed.append(v1_embs[v1_key][0].content)

        # Overall semantic similarity (mean of best matches for each v2 chunk)
        if sim_matrix.size > 0:
            best_per_v2 = sim_matrix.max(axis=1)
            semantic_sim = float(np.mean(best_per_v2))
        else:
            semantic_sim = 0.0

        # Change magnitude: fraction of chunks that changed + weighted by severity
        total = len(v2_keys)
        n_changed = len(added) + len(removed) + len(modified)
        change_mag = n_changed / max(total, 1)

        diff = SemanticDiff(
            doc_id=doc_id,
            v1_id=v1_id,
            v2_id=v2_id,
            added_chunks=added,
            removed_chunks=removed,
            modified_chunks=modified,
            semantic_similarity=round(semantic_sim, 4),
            change_magnitude=round(change_mag, 4),
        )

        # Generate natural language summary
        diff.change_summary = self.summarize_changes(diff)
        return diff

    # ─── LLM summary ─────────────────────────────────────────────────────────

    def summarize_changes(self, diff: SemanticDiff) -> str:
        """Use phi3:mini to generate a plain English summary of the diff."""
        v1_ver = self.store.get_version(diff.doc_id, diff.v1_id)
        v2_ver = self.store.get_version(diff.doc_id, diff.v2_id)
        v1_date = v1_ver.timestamp.strftime("%Y-%m-%d") if v1_ver else diff.v1_id
        v2_date = v2_ver.timestamp.strftime("%Y-%m-%d") if v2_ver else diff.v2_id

        added_text = "\n".join(diff.added_chunks[:2]) if diff.added_chunks else "None"
        removed_text = "\n".join(diff.removed_chunks[:2]) if diff.removed_chunks else "None"
        modified_text = "\n".join(
            f"OLD: {old[:150]}\nNEW: {new[:150]}"
            for old, new in diff.modified_chunks[:2]
        ) if diff.modified_chunks else "None"

        prompt = (
            f"Compare two versions of a document and summarize what changed.\n\n"
            f"VERSION 1 date: {v1_date}\n"
            f"VERSION 2 date: {v2_date}\n\n"
            f"ADDED content (new in v2):\n{added_text[:400]}\n\n"
            f"REMOVED content (in v1, not v2):\n{removed_text[:400]}\n\n"
            f"MODIFIED content:\n{modified_text[:600]}\n\n"
            f"Overall similarity: {diff.semantic_similarity:.2f} (1.0=identical, 0.0=completely different)\n\n"
            f"Summarize the key changes in 2-4 sentences. Be specific about what was added, removed, or changed:"
        )

        try:
            return _ollama_generate(prompt)
        except Exception as e:
            logger.error("Change summary generation failed: %s", e)
            n_total = len(diff.added_chunks) + len(diff.removed_chunks) + len(diff.modified_chunks)
            return (
                f"Between {v1_date} and {v2_date}: {len(diff.added_chunks)} section(s) added, "
                f"{len(diff.removed_chunks)} removed, {len(diff.modified_chunks)} modified. "
                f"Overall similarity: {diff.semantic_similarity:.2f}."
            )

    # ─── Semantic drift ───────────────────────────────────────────────────────

    def detect_semantic_drift(self, doc_id: str) -> list[tuple[str, str, float]]:
        """Return (v1_id, v2_id, drift_score) for consecutive version pairs."""
        versions = self.store.get_all_versions(doc_id)
        results = []
        for i in range(len(versions) - 1):
            v1 = versions[i]
            v2 = versions[i + 1]
            diff = self.compute_diff(doc_id, v1.version_id, v2.version_id)
            drift = 1.0 - diff.semantic_similarity
            results.append((v1.version_id, v2.version_id, round(drift, 4)))
        return results

    # ─── Supersession check ──────────────────────────────────────────────────

    def find_superseded_content(
        self, chunk_content: str, doc_id: str, threshold: float = 0.80
    ) -> Optional[str]:
        """
        Given a chunk, check whether it has been superseded in a newer version.
        Returns the newer version_id if found, else None.

        threshold: cosine similarity above which we consider the content still
        present in the latest version (not superseded). 0.80 balances precision
        vs. recall for incremental regulatory amendments; 0.85 is too strict.
        """
        latest = self.store.get_latest(doc_id)
        if not latest:
            return None

        # Embed the query chunk
        q_emb = self.embedder.embed_query(chunk_content)

        # Check if any chunk in the latest version is a close match
        latest_chunks = self.store.get_chunks(doc_id, latest.version_id)
        for chunk in latest_chunks:
            emb = self.store.get_embedding(chunk.chunk_id)
            if emb is None:
                continue
            sim = _cosine_sim(q_emb, emb)
            if sim >= threshold:
                return None  # content still present in latest → not superseded

        # No matching chunk in latest → content has been superseded
        return latest.version_id

    # ─── Utility ─────────────────────────────────────────────────────────────

    def compute_chunk_similarity(self, chunk1: str, chunk2: str) -> float:
        emb1 = self.embedder.embed_query(chunk1)
        emb2 = self.embedder.embed_query(chunk2)
        return round(_cosine_sim(emb1, emb2), 4)
