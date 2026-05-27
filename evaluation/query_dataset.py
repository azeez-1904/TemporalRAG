"""
Query dataset builder for TemporalRAG evaluation.

Generates 200 synthetic evaluation questions with ground truth answers
covering all four temporal intent types.
"""

import json
import logging
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).parent.parent))
from core.document_store import DocumentStore

logger = logging.getLogger(__name__)

OLLAMA_BASE = "http://localhost:11434"
OUTPUT_FILE = Path(__file__).parent.parent / "evaluation" / "query_dataset.json"


def _ollama_generate(prompt: str, max_tokens: int = 300) -> str:
    payload = {
        "model": "phi3:mini",
        "prompt": prompt,
        "stream": False,
        "options": {"num_predict": max_tokens, "temperature": 0.4},
    }
    r = requests.post(f"{OLLAMA_BASE}/api/generate", json=payload, timeout=300)
    r.raise_for_status()
    return r.json()["response"].strip()


def _generate_current_question(title: str, content: str) -> tuple[str, str]:
    prompt = (
        f"Document title: {title}\n\n"
        f"Content excerpt:\n{content[:500]}\n\n"
        f"Write one factual question that can be answered from this document. "
        f"The question should ask about the current/present state of something specific "
        f"(fee amounts, deadlines, requirements, procedures). "
        f"Then write a short ground-truth answer (1-2 sentences).\n\n"
        f"Format:\nQ: [question]\nA: [answer]"
    )
    resp = _ollama_generate(prompt)
    q, a = _parse_qa(resp)
    return q, a


def _generate_point_in_time_question(
    title: str, content: str, date_str: str
) -> tuple[str, str]:
    prompt = (
        f"Document title: {title}\n"
        f"Document date: {date_str}\n\n"
        f"Content:\n{content[:500]}\n\n"
        f"Write one question asking about what the policy or rule was AS OF {date_str}. "
        f"The question must include the year {date_str[:4]}. "
        f"Then write a short ground-truth answer based on the content.\n\n"
        f"Format:\nQ: [question including year]\nA: [answer]"
    )
    resp = _ollama_generate(prompt)
    q, a = _parse_qa(resp)
    if date_str[:4] not in q:
        q = f"What was the policy on this matter in {date_str[:4]}? " + q
    return q, a


def _generate_change_question(
    title: str,
    v1_content: str,
    v2_content: str,
    v1_date: str,
    v2_date: str,
) -> tuple[str, str]:
    prompt = (
        f"Document title: {title}\n\n"
        f"VERSION 1 ({v1_date}):\n{v1_content[:400]}\n\n"
        f"VERSION 2 ({v2_date}):\n{v2_content[:400]}\n\n"
        f"Write one question asking what changed between these two versions "
        f"(mention both years {v1_date[:4]} and {v2_date[:4]}). "
        f"Then write a ground-truth answer describing the key difference.\n\n"
        f"Format:\nQ: [question]\nA: [answer]"
    )
    resp = _ollama_generate(prompt)
    return _parse_qa(resp)


def _generate_currency_question(
    title: str, content: str, v1_date: str, is_superseded: bool
) -> tuple[str, str]:
    prompt = (
        f"Document title: {title}\n"
        f"This document is from {v1_date}.\n"
        f"Is it still current: {'NO - superseded by a later version' if is_superseded else 'YES - this is the current version'}.\n\n"
        f"Content:\n{content[:400]}\n\n"
        f"Write one question asking if the {v1_date[:4]} policy on this topic is still current. "
        f"Then write a ground-truth answer.\n\n"
        f"Format:\nQ: [question]\nA: [answer]"
    )
    resp = _ollama_generate(prompt)
    return _parse_qa(resp)


def _generate_trend_question(title: str, all_contents: list[str]) -> tuple[str, str]:
    combined = "\n\n---\n\n".join(c[:200] for c in all_contents[:3])
    prompt = (
        f"Document title: {title}\n\n"
        f"Multiple versions over time:\n{combined}\n\n"
        f"Write one question asking how this policy or topic has evolved or changed over time. "
        f"Use phrases like 'over time', 'trend', or 'evolved'. "
        f"Then write a ground-truth answer summarizing the trend.\n\n"
        f"Format:\nQ: [question]\nA: [answer]"
    )
    resp = _ollama_generate(prompt)
    return _parse_qa(resp)


def _parse_qa(text: str) -> tuple[str, str]:
    """Extract Q and A from LLM response."""
    q = ""
    a = ""
    for line in text.splitlines():
        line = line.strip()
        if line.lower().startswith("q:") and not q:
            q = line[2:].strip()
        elif line.lower().startswith("a:") and not a:
            a = line[2:].strip()
    if not q:
        q = text[:100].strip()
    if not a:
        a = "See document for details."
    return q, a


def build_query_dataset(store: DocumentStore, max_docs: int = 35) -> list[dict]:
    """Generate evaluation queries for all documents in the corpus."""
    docs = store.list_docs()[:max_docs]
    dataset = []
    q_counter = 1

    for doc_id in docs:
        versions = store.get_all_versions(doc_id)
        if not versions:
            continue

        title_row = store._conn.execute(
            "SELECT title FROM documents WHERE doc_id = ? LIMIT 1", (doc_id,)
        ).fetchone()
        title = title_row["title"] if title_row and title_row["title"] else doc_id

        v_latest = store.get_latest(doc_id)
        v1 = versions[0]
        v_last = versions[-1]

        logger.info("Generating queries for %s (%s, %d versions)", doc_id, title[:40], len(versions))

        # ── CURRENT queries (2 per doc) ──
        for _ in range(2):
            try:
                q, a = _generate_current_question(title, v_latest.content)
                dataset.append({
                    "query_id": f"q{q_counter:04d}",
                    "query": q,
                    "intent": "current",
                    "target_date": None,
                    "date_range": None,
                    "doc_id": doc_id,
                    "ground_truth_version": v_latest.version_id,
                    "ground_truth_answer": a,
                    "ground_truth_chunks": [],
                })
                q_counter += 1
            except Exception as e:
                logger.warning("CURRENT query generation error for %s: %s", doc_id, e)

        # ── POINT_IN_TIME queries (2 per doc using v1) ──
        for _ in range(2):
            try:
                date_str = v1.timestamp.strftime("%Y-%m-%d")
                q, a = _generate_point_in_time_question(title, v1.content, date_str)
                dataset.append({
                    "query_id": f"q{q_counter:04d}",
                    "query": q,
                    "intent": "point_in_time",
                    "target_date": date_str,
                    "date_range": None,
                    "doc_id": doc_id,
                    "ground_truth_version": v1.version_id,
                    "ground_truth_answer": a,
                    "ground_truth_chunks": [],
                })
                q_counter += 1
            except Exception as e:
                logger.warning("POINT_IN_TIME query error for %s: %s", doc_id, e)

        # ── CHANGE queries (1 per consecutive version pair, max 2) ──
        for i in range(min(len(versions) - 1, 2)):
            va = versions[i]
            vb = versions[i + 1]
            try:
                q, a = _generate_change_question(
                    title, va.content, vb.content,
                    va.timestamp.strftime("%Y-%m-%d"),
                    vb.timestamp.strftime("%Y-%m-%d"),
                )
                dataset.append({
                    "query_id": f"q{q_counter:04d}",
                    "query": q,
                    "intent": "change",
                    "target_date": None,
                    "date_range": [
                        va.timestamp.strftime("%Y-%m-%d"),
                        vb.timestamp.strftime("%Y-%m-%d"),
                    ],
                    "doc_id": doc_id,
                    "ground_truth_version": vb.version_id,
                    "ground_truth_answer": a,
                    "ground_truth_chunks": [],
                })
                q_counter += 1
            except Exception as e:
                logger.warning("CHANGE query error for %s: %s", doc_id, e)

        # ── CURRENCY query (1 per doc using v1) ──
        try:
            is_superseded = v1.superseded_by is not None
            q, a = _generate_currency_question(
                title, v1.content,
                v1.timestamp.strftime("%Y-%m-%d"),
                is_superseded,
            )
            dataset.append({
                "query_id": f"q{q_counter:04d}",
                "query": q,
                "intent": "currency",
                "target_date": v1.timestamp.strftime("%Y-%m-%d"),
                "date_range": None,
                "doc_id": doc_id,
                "ground_truth_version": v_latest.version_id,
                "ground_truth_answer": a,
                "ground_truth_chunks": [],
            })
            q_counter += 1
        except Exception as e:
            logger.warning("CURRENCY query error for %s: %s", doc_id, e)

        # ── TREND query (1 per doc if 3+ versions) ──
        if len(versions) >= 3:
            try:
                all_contents = [v.content for v in versions]
                q, a = _generate_trend_question(title, all_contents)
                dataset.append({
                    "query_id": f"q{q_counter:04d}",
                    "query": q,
                    "intent": "trend",
                    "target_date": None,
                    "date_range": [
                        versions[0].timestamp.strftime("%Y-%m-%d"),
                        versions[-1].timestamp.strftime("%Y-%m-%d"),
                    ],
                    "doc_id": doc_id,
                    "ground_truth_version": None,
                    "ground_truth_answer": a,
                    "ground_truth_chunks": [],
                })
                q_counter += 1
            except Exception as e:
                logger.warning("TREND query error for %s: %s", doc_id, e)

    return dataset


if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    store = DocumentStore()
    stats = store.stats()
    print(f"Store: {stats}")

    print("Building query dataset...")
    dataset = build_query_dataset(store)

    OUTPUT_FILE.write_text(json.dumps(dataset, indent=2, default=str))
    print(f"\nSaved {len(dataset)} queries to {OUTPUT_FILE}")

    # Intent distribution
    intents = {}
    for q in dataset:
        intents[q["intent"]] = intents.get(q["intent"], 0) + 1
    print(f"Intent distribution: {intents}")
