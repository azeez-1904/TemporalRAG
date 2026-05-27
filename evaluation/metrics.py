"""
Evaluation metrics for TemporalRAG — implemented from scratch.

No sklearn, no nltk required. Pure Python + numpy.
"""

import re
from collections import Counter
from typing import Optional


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\b[a-z0-9]+\b", text.lower())


def _ngrams(tokens: list[str], n: int) -> list[tuple]:
    return [tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1)]


def rouge_1(prediction: str, reference: str) -> float:
    """Unigram recall-oriented overlap (ROUGE-1)."""
    pred_tokens = _tokenize(prediction)
    ref_tokens = _tokenize(reference)
    if not ref_tokens:
        return 0.0
    pred_counts = Counter(pred_tokens)
    ref_counts = Counter(ref_tokens)
    overlap = sum(min(pred_counts[t], ref_counts[t]) for t in ref_counts)
    return overlap / len(ref_tokens)


def rouge_2(prediction: str, reference: str) -> float:
    """Bigram recall-oriented overlap (ROUGE-2)."""
    pred_bi = _ngrams(_tokenize(prediction), 2)
    ref_bi = _ngrams(_tokenize(reference), 2)
    if not ref_bi:
        return 0.0
    pred_counts = Counter(pred_bi)
    ref_counts = Counter(ref_bi)
    overlap = sum(min(pred_counts[g], ref_counts[g]) for g in ref_counts)
    return overlap / len(ref_bi)


def entity_overlap(prediction: str, reference: str) -> float:
    """
    Overlap of capitalized noun phrases (proxy for named entity overlap).
    Extracts sequences of capitalized words and measures F1.
    """
    def extract_entities(text: str) -> set[str]:
        # Match sequences of Title Case words (2+ chars)
        matches = re.findall(r"\b[A-Z][a-z]{1,}(?:\s+[A-Z][a-z]{1,})*\b", text)
        return {m.lower() for m in matches if len(m) > 3}

    pred_ents = extract_entities(prediction)
    ref_ents = extract_entities(reference)

    if not ref_ents:
        return 1.0 if not pred_ents else 0.0

    overlap = pred_ents & ref_ents
    precision = len(overlap) / len(pred_ents) if pred_ents else 0.0
    recall = len(overlap) / len(ref_ents)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def temporal_accuracy(predicted_version: Optional[str], ground_truth_version: Optional[str]) -> float:
    """Exact version match."""
    if predicted_version is None or ground_truth_version is None:
        return 0.0
    return 1.0 if predicted_version == ground_truth_version else 0.0


def version_precision_at_k(
    retrieved_versions: list[str], correct_version: str, k: int
) -> float:
    """Was the correct version in the top-k retrieved chunks?"""
    top_k = retrieved_versions[:k]
    return 1.0 if correct_version in top_k else 0.0


def change_detection_f1(
    predicted_changes: list[dict],  # [{chunk_id, change_type}]
    actual_changes: list[dict],      # [{chunk_id, change_type}]
) -> dict[str, float]:
    """Chunk-level change detection precision/recall/F1."""
    pred_set = {(c.get("chunk_id", ""), c.get("change_type", "")) for c in predicted_changes}
    actual_set = {(c.get("chunk_id", ""), c.get("change_type", "")) for c in actual_changes}

    if not actual_set:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    tp = len(pred_set & actual_set)
    precision = tp / len(pred_set) if pred_set else 0.0
    recall = tp / len(actual_set)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}


def aggregate_metrics(scores: list[float]) -> dict[str, float]:
    """Compute mean, median, std for a list of scores."""
    if not scores:
        return {"mean": 0.0, "median": 0.0, "std": 0.0, "n": 0}
    n = len(scores)
    mean = sum(scores) / n
    sorted_s = sorted(scores)
    median = sorted_s[n // 2] if n % 2 == 1 else (sorted_s[n//2 - 1] + sorted_s[n//2]) / 2
    variance = sum((s - mean) ** 2 for s in scores) / n
    std = variance ** 0.5
    return {
        "mean": round(mean, 4),
        "median": round(median, 4),
        "std": round(std, 4),
        "n": n,
    }
