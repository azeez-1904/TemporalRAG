"""
TemporalGenerator — specialized prompt templates for each temporal query type.

Uses phi3:mini via llama.cpp Vulkan server (port 8080). Falls back to Ollama
if the server isn't running. All responses include temporal metadata.
"""

import logging
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import requests

from core.change_analyzer import SemanticDiff
from core.temporal_retriever import RetrievedChunk

logger = logging.getLogger(__name__)

LLAMA_SERVER_BASE = "http://127.0.0.1:8080"
OLLAMA_BASE = "http://localhost:11434"
MAX_TOKENS = 400
TEMPERATURE = 0.2


@dataclass
class GeneratedAnswer:
    answer: str
    temporal_context: str
    confidence: str                         # "high" | "medium" | "low"
    supersession_warning: Optional[str] = None
    sources: list[RetrievedChunk] = field(default_factory=list)
    generation_time_s: float = 0.0
    tok_per_sec: float = 0.0
    backend: str = "unknown"


def _get_vram() -> list[dict]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.free,memory.used",
             "--format=csv,noheader,nounits"],
            text=True,
        )
        result = []
        for line in out.strip().splitlines():
            idx, free, used = [x.strip() for x in line.split(",")]
            result.append({"gpu": int(idx), "free_mb": float(free), "used_mb": float(used)})
        return result
    except Exception as e:
        return [{"error": str(e)}]


def _llama_server_healthy() -> bool:
    try:
        r = requests.get(f"{LLAMA_SERVER_BASE}/health", timeout=3)
        return r.status_code == 200
    except Exception:
        return False


def _generate_llama(prompt: str) -> tuple[str, float, float]:
    """Call llama.cpp /completion endpoint. Returns (text, latency_s, tok_per_sec)."""
    payload = {
        "prompt": prompt,
        "n_predict": MAX_TOKENS,
        "temperature": TEMPERATURE,
        "stop": ["</s>", "<|end|>", "<|endoftext|>", "\n\n\n"],
        "stream": False,
    }
    t0 = time.perf_counter()
    r = requests.post(f"{LLAMA_SERVER_BASE}/completion", json=payload, timeout=600)
    elapsed = time.perf_counter() - t0
    r.raise_for_status()
    data = r.json()
    text = data.get("content", "").strip()
    tps = data.get("timings", {}).get("predicted_per_second", 0.0) or 0.0
    if not tps and elapsed > 0:
        tps = data.get("tokens_predicted", 0) / elapsed
    return text, elapsed, float(tps)


def _generate_ollama(prompt: str) -> tuple[str, float, float]:
    """Fallback: call Ollama phi3:mini. Returns (text, latency_s, tok_per_sec)."""
    payload = {
        "model": "phi3:mini",
        "prompt": prompt,
        "stream": False,
        "options": {"num_predict": MAX_TOKENS, "temperature": TEMPERATURE},
    }
    t0 = time.perf_counter()
    r = requests.post(f"{OLLAMA_BASE}/api/generate", json=payload, timeout=600)
    elapsed = time.perf_counter() - t0
    r.raise_for_status()
    data = r.json()
    text = data.get("response", "").strip()
    # Ollama doesn't expose tok/s directly
    n_eval = data.get("eval_count", 0)
    tps = n_eval / elapsed if elapsed > 0 and n_eval > 0 else 0.0
    return text, elapsed, tps


def _generate(prompt: str) -> tuple[str, float, float, str]:
    """Generate with llama-server if running, else Ollama."""
    if _llama_server_healthy():
        text, elapsed, tps = _generate_llama(prompt)
        return text, elapsed, tps, "llama-server"
    else:
        text, elapsed, tps = _generate_ollama(prompt)
        return text, elapsed, tps, "ollama"


def _format_chunks(chunks: list[RetrievedChunk], max_chars: int = 1500) -> str:
    parts = []
    used = 0
    for ch in chunks:
        snippet = ch.content[:400]
        entry = f"[{ch.doc_id} | {ch.version_id} | {ch.timestamp.strftime('%Y-%m-%d')}]\n{snippet}"
        if used + len(entry) > max_chars:
            break
        parts.append(entry)
        used += len(entry)
    return "\n\n---\n\n".join(parts)


def _confidence(chunks: list[RetrievedChunk]) -> str:
    if not chunks:
        return "low"
    avg_score = sum(c.similarity_score for c in chunks) / len(chunks)
    if avg_score >= 0.75:
        return "high"
    if avg_score >= 0.55:
        return "medium"
    return "low"


# ─── TemporalGenerator ────────────────────────────────────────────────────────

class TemporalGenerator:

    # ─── 1. Current ──────────────────────────────────────────────────────────

    def generate_current(
        self, query: str, retrieved_chunks: list[RetrievedChunk]
    ) -> GeneratedAnswer:
        context = _format_chunks(retrieved_chunks)
        prompt = (
            "You are a helpful assistant. Answer the question using only the provided context.\n"
            "If the context does not contain enough information, say so clearly.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {query}\n\nAnswer:"
        )
        vram_pre = _get_vram()
        text, elapsed, tps, backend = _generate(prompt)
        vram_post = _get_vram()

        supersession_warning = None
        for ch in retrieved_chunks:
            if ch.is_superseded:
                supersession_warning = (
                    f"Note: some retrieved content is from a superseded version "
                    f"({ch.version_id}). A newer version exists."
                )
                break

        sources_with_dates = ", ".join(
            f"{c.doc_id}/{c.version_id} ({c.timestamp.strftime('%Y-%m-%d')})"
            for c in retrieved_chunks[:3]
        )

        return GeneratedAnswer(
            answer=text,
            temporal_context=f"Based on latest versions. Sources: {sources_with_dates}",
            confidence=_confidence(retrieved_chunks),
            supersession_warning=supersession_warning,
            sources=retrieved_chunks,
            generation_time_s=round(elapsed, 3),
            tok_per_sec=round(tps, 2),
            backend=backend,
        )

    # ─── 2. Point-in-time ────────────────────────────────────────────────────

    def generate_point_in_time(
        self,
        query: str,
        retrieved_chunks: list[RetrievedChunk],
        target_date: datetime,
    ) -> GeneratedAnswer:
        date_str = target_date.strftime("%Y-%m-%d")
        context = _format_chunks(retrieved_chunks)
        prompt = (
            f"You are answering a question based on documents from {date_str}.\n"
            f"This may not reflect current policy. Answer based only on the historical context below.\n\n"
            f"Historical context (from {date_str}):\n{context}\n\n"
            f"Question: {query}\n\n"
            f"Answer based only on the historical document above:"
        )

        text, elapsed, tps, backend = _generate(prompt)

        supersession_warning = None
        for ch in retrieved_chunks:
            if ch.is_superseded:
                supersession_warning = (
                    f"Warning: this information is from {date_str} and has been superseded "
                    f"by a later version ({ch.superseded_by_version}). "
                    f"Current policies may differ."
                )
                break

        return GeneratedAnswer(
            answer=text,
            temporal_context=f"Based on documents as of {date_str}",
            confidence=_confidence(retrieved_chunks),
            supersession_warning=supersession_warning,
            sources=retrieved_chunks,
            generation_time_s=round(elapsed, 3),
            tok_per_sec=round(tps, 2),
            backend=backend,
        )

    # ─── 3. Change summary ───────────────────────────────────────────────────

    def generate_change_summary(
        self, query: str, diff: SemanticDiff
    ) -> GeneratedAnswer:
        v1_ver = None  # we'll use diff fields
        added = "\n".join(diff.added_chunks[:2])[:500] or "None"
        removed = "\n".join(diff.removed_chunks[:2])[:500] or "None"
        modified = "\n".join(
            f"OLD: {o[:150]}\nNEW: {n[:150]}"
            for o, n in diff.modified_chunks[:2]
        )[:600] or "None"

        prompt = (
            f"Compare two versions of a document and explain what changed.\n\n"
            f"Document: {diff.doc_id}\n"
            f"VERSION 1 ({diff.v1_id}):\n"
            f"Removed content: {removed}\n\n"
            f"VERSION 2 ({diff.v2_id}):\n"
            f"Added content: {added}\n\n"
            f"Modified sections:\n{modified}\n\n"
            f"Question: {query}\n\n"
            f"Summarize the key differences in plain language:"
        )

        text, elapsed, tps, backend = _generate(prompt)

        return GeneratedAnswer(
            answer=text,
            temporal_context=(
                f"Change analysis: {diff.v1_id} → {diff.v2_id} | "
                f"similarity={diff.semantic_similarity:.2f} | "
                f"magnitude={diff.change_magnitude:.2f}"
            ),
            confidence="high" if diff.change_magnitude > 0.1 else "medium",
            supersession_warning=None,
            sources=[],
            generation_time_s=round(elapsed, 3),
            tok_per_sec=round(tps, 2),
            backend=backend,
        )

    # ─── 4. Currency check ───────────────────────────────────────────────────

    def generate_currency_check(
        self,
        query: str,
        chunk: RetrievedChunk,
        latest_version: Optional[str],
    ) -> GeneratedAnswer:
        is_current = not chunk.is_superseded
        status = "still current" if is_current else f"superseded by {latest_version}"

        prompt = (
            f"You are a document currency checker.\n\n"
            f"Document: {chunk.doc_id}\n"
            f"Retrieved from version: {chunk.version_id} ({chunk.timestamp.strftime('%Y-%m-%d')})\n"
            f"Status: This content is {status}\n\n"
            f"Content:\n{chunk.content[:600]}\n\n"
            f"Question: {query}\n\n"
            f"Answer whether this information is current and explain:"
        )

        text, elapsed, tps, backend = _generate(prompt)

        warning = None
        if not is_current:
            warning = (
                f"This content from {chunk.timestamp.strftime('%Y-%m-%d')} "
                f"has been superseded by version {latest_version}."
            )

        return GeneratedAnswer(
            answer=text,
            temporal_context=f"Currency check for {chunk.doc_id} {chunk.version_id}: {status}",
            confidence="high",
            supersession_warning=warning,
            sources=[chunk],
            generation_time_s=round(elapsed, 3),
            tok_per_sec=round(tps, 2),
            backend=backend,
        )

    # ─── 5. Trend analysis ───────────────────────────────────────────────────

    def generate_trend_analysis(
        self,
        query: str,
        version_chunks: list[RetrievedChunk],
    ) -> GeneratedAnswer:
        # Group by version for the prompt
        by_version: dict[str, list[str]] = {}
        for ch in version_chunks:
            key = f"{ch.version_id} ({ch.timestamp.strftime('%Y-%m-%d')})"
            by_version.setdefault(key, []).append(ch.content[:300])

        context_parts = []
        for ver_label, contents in sorted(by_version.items()):
            context_parts.append(f"--- {ver_label} ---\n" + "\n".join(contents[:2]))
        context = "\n\n".join(context_parts[:5])

        prompt = (
            f"Analyze how the following policy/document has evolved across versions.\n\n"
            f"Document versions (chronological):\n{context}\n\n"
            f"Question: {query}\n\n"
            f"Describe the trend or evolution observed across versions:"
        )

        text, elapsed, tps, backend = _generate(prompt)

        date_range = ""
        if version_chunks:
            dates = [c.timestamp for c in version_chunks]
            date_range = (
                f"{min(dates).strftime('%Y-%m-%d')} to {max(dates).strftime('%Y-%m-%d')}"
            )

        return GeneratedAnswer(
            answer=text,
            temporal_context=f"Trend analysis across {len(by_version)} versions ({date_range})",
            confidence=_confidence(version_chunks),
            supersession_warning=None,
            sources=version_chunks,
            generation_time_s=round(elapsed, 3),
            tok_per_sec=round(tps, 2),
            backend=backend,
        )
