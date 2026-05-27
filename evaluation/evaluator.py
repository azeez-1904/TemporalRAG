"""
TemporalRAGEvaluator — runs the full evaluation suite for TemporalRAG.

Compares TemporalRAG (version-aware) vs standard RAG (baseline) on all
four temporal intent types.
"""

import json
import logging
import sys
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).parent.parent))
from core.change_analyzer import ChangeAnalyzer, SemanticDiff
from core.document_store import DocumentStore, _parse_date
from core.query_parser import QueryParser, TemporalIntent
from core.temporal_embedder import TemporalEmbedder
from core.temporal_generator import TemporalGenerator
from core.temporal_retriever import TemporalRetriever
from evaluation.metrics import (
    aggregate_metrics, change_detection_f1, entity_overlap,
    rouge_1, rouge_2, temporal_accuracy, version_precision_at_k,
)

logger = logging.getLogger(__name__)


@dataclass
class RetrievalMetrics:
    temporal_accuracy: float = 0.0
    version_precision_at_1: float = 0.0
    version_precision_at_3: float = 0.0
    rouge_1: float = 0.0
    rouge_2: float = 0.0
    entity_overlap: float = 0.0


@dataclass
class ChangeMetrics:
    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0
    mean_similarity: float = 0.0
    mean_magnitude: float = 0.0


@dataclass
class QualityMetrics:
    rouge_1: float = 0.0
    rouge_2: float = 0.0
    entity_overlap: float = 0.0
    n_evaluated: int = 0


@dataclass
class ComparisonMetrics:
    temporal_intent: str = ""
    temporal_rag_temporal_accuracy: float = 0.0
    baseline_temporal_accuracy: float = 0.0
    temporal_rag_rouge_1: float = 0.0
    baseline_rouge_1: float = 0.0
    improvement: float = 0.0


class TemporalRAGEvaluator:
    def __init__(
        self,
        store: DocumentStore,
        embedder: TemporalEmbedder,
        retriever: TemporalRetriever,
        generator: TemporalGenerator,
        parser: QueryParser,
        analyzer: ChangeAnalyzer,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.retriever = retriever
        self.generator = generator
        self.parser = parser
        self.analyzer = analyzer

    # ─── 1. Retrieval accuracy ────────────────────────────────────────────────

    def evaluate_retrieval_accuracy(self, query_dataset: list[dict]) -> dict:
        """Did the system retrieve the correct version's chunks?"""
        pit_queries = [q for q in query_dataset if q["intent"] == "point_in_time"]
        if not pit_queries:
            return {}

        t_acc, vp1, vp3, r1, r2, eo = [], [], [], [], [], []

        for qdata in pit_queries:
            if not qdata.get("target_date") or not qdata.get("ground_truth_version"):
                continue
            try:
                chunks = self.retriever.retrieve_at_time(
                    qdata["query"], qdata["target_date"], top_k=3
                )
                retrieved_versions = [c.version_id for c in chunks]
                gt_version = qdata["ground_truth_version"]

                t_acc.append(temporal_accuracy(
                    retrieved_versions[0] if retrieved_versions else None, gt_version
                ))
                vp1.append(version_precision_at_k(retrieved_versions, gt_version, 1))
                vp3.append(version_precision_at_k(retrieved_versions, gt_version, 3))

                if chunks and qdata.get("ground_truth_answer"):
                    answer_text = " ".join(c.content for c in chunks[:2])
                    gt = qdata["ground_truth_answer"]
                    r1.append(rouge_1(answer_text, gt))
                    r2.append(rouge_2(answer_text, gt))
                    eo.append(entity_overlap(answer_text, gt))
            except Exception as e:
                logger.warning("Retrieval eval error: %s", e)

        return {
            "temporal_accuracy": aggregate_metrics(t_acc),
            "version_precision_at_1": aggregate_metrics(vp1),
            "version_precision_at_3": aggregate_metrics(vp3),
            "rouge_1": aggregate_metrics(r1),
            "rouge_2": aggregate_metrics(r2),
            "entity_overlap": aggregate_metrics(eo),
            "n_evaluated": len(t_acc),
        }

    # ─── 2. Temporal precision ───────────────────────────────────────────────

    def evaluate_temporal_precision(self, query_dataset: list[dict]) -> float:
        """Overall temporal precision across all temporal intent types."""
        correct = 0
        total = 0
        for qdata in query_dataset:
            intent = qdata["intent"]
            gt_ver = qdata.get("ground_truth_version")
            if not gt_ver or intent == "trend":
                continue
            try:
                if intent == "point_in_time" and qdata.get("target_date"):
                    chunks = self.retriever.retrieve_at_time(
                        qdata["query"], qdata["target_date"], top_k=1
                    )
                elif intent in ("current", "currency"):
                    chunks = self.retriever.retrieve_current(qdata["query"], top_k=1)
                else:
                    continue

                predicted = chunks[0].version_id if chunks else None
                if temporal_accuracy(predicted, gt_ver) == 1.0:
                    correct += 1
                total += 1
            except Exception as e:
                logger.warning("Temporal precision eval error: %s", e)

        return round(correct / max(total, 1), 4)

    # ─── 3. Change detection ─────────────────────────────────────────────────

    def evaluate_change_detection(self, diff_pairs: list[tuple[str, str, str]]) -> dict:
        """
        Evaluate ChangeAnalyzer on (doc_id, v1_id, v2_id) pairs.
        diff_pairs: list of (doc_id, v1_id, v2_id)
        """
        magnitudes = []
        similarities = []
        n_added = []
        n_removed = []
        n_modified = []

        for doc_id, v1_id, v2_id in diff_pairs:
            try:
                diff = self.analyzer.compute_diff(doc_id, v1_id, v2_id)
                magnitudes.append(diff.change_magnitude)
                similarities.append(diff.semantic_similarity)
                n_added.append(len(diff.added_chunks))
                n_removed.append(len(diff.removed_chunks))
                n_modified.append(len(diff.modified_chunks))
            except Exception as e:
                logger.warning("Change detection error for %s %s-%s: %s", doc_id, v1_id, v2_id, e)

        return {
            "n_pairs_evaluated": len(magnitudes),
            "change_magnitude": aggregate_metrics(magnitudes),
            "semantic_similarity": aggregate_metrics(similarities),
            "avg_added_chunks": aggregate_metrics(n_added),
            "avg_removed_chunks": aggregate_metrics(n_removed),
            "avg_modified_chunks": aggregate_metrics(n_modified),
        }

    # ─── 4. Answer quality ───────────────────────────────────────────────────

    def evaluate_answer_quality(self, query_dataset: list[dict]) -> dict:
        """ROUGE-1, ROUGE-2, entity overlap vs ground truth answers."""
        r1_scores, r2_scores, eo_scores = [], [], []

        for qdata in query_dataset[:50]:  # cap at 50 to avoid long runs
            if not qdata.get("ground_truth_answer"):
                continue
            try:
                intent = qdata["intent"]
                parsed = self.parser.parse(qdata["query"])

                if intent == "current":
                    chunks = self.retriever.retrieve_current(qdata["query"], top_k=3)
                    result = self.generator.generate_current(qdata["query"], chunks)
                elif intent == "point_in_time" and qdata.get("target_date"):
                    chunks = self.retriever.retrieve_at_time(
                        qdata["query"], qdata["target_date"], top_k=3
                    )
                    result = self.generator.generate_point_in_time(
                        qdata["query"], chunks, _parse_date(qdata["target_date"])
                    )
                else:
                    chunks = self.retriever.retrieve_current(qdata["query"], top_k=3)
                    result = self.generator.generate_current(qdata["query"], chunks)

                gt = qdata["ground_truth_answer"]
                r1_scores.append(rouge_1(result.answer, gt))
                r2_scores.append(rouge_2(result.answer, gt))
                eo_scores.append(entity_overlap(result.answer, gt))
            except Exception as e:
                logger.warning("Answer quality eval error: %s", e)

        return {
            "rouge_1": aggregate_metrics(r1_scores),
            "rouge_2": aggregate_metrics(r2_scores),
            "entity_overlap": aggregate_metrics(eo_scores),
            "n_evaluated": len(r1_scores),
        }

    # ─── 5. Baseline comparison ──────────────────────────────────────────────

    def compare_vs_baseline(self, query_dataset: list[dict]) -> dict:
        """
        Compare TemporalRAG vs standard RAG (always retrieves latest version).
        Returns per-intent comparison metrics.
        """
        results = {}

        for intent in [TemporalIntent.CURRENT, TemporalIntent.POINT_IN_TIME,
                       TemporalIntent.CURRENCY, TemporalIntent.TREND]:
            subset = [q for q in query_dataset if q["intent"] == intent]
            if not subset:
                continue

            temporal_r1, baseline_r1 = [], []
            temporal_t_acc, baseline_t_acc = [], []

            for qdata in subset[:20]:  # 20 per intent
                gt_ver = qdata.get("ground_truth_version")
                gt_ans = qdata.get("ground_truth_answer", "")
                if not gt_ans:
                    continue

                try:
                    # TemporalRAG
                    if intent == "point_in_time" and qdata.get("target_date"):
                        t_chunks = self.retriever.retrieve_at_time(
                            qdata["query"], qdata["target_date"], top_k=3
                        )
                    else:
                        t_chunks = self.retriever.retrieve_current(qdata["query"], top_k=3)

                    t_context = " ".join(c.content for c in t_chunks[:2])
                    temporal_r1.append(rouge_1(t_context, gt_ans))
                    if gt_ver and t_chunks:
                        temporal_t_acc.append(temporal_accuracy(t_chunks[0].version_id, gt_ver))

                    # Baseline: always current
                    b_chunks = self.retriever.retrieve_current(qdata["query"], top_k=3)
                    b_context = " ".join(c.content for c in b_chunks[:2])
                    baseline_r1.append(rouge_1(b_context, gt_ans))
                    if gt_ver and b_chunks:
                        baseline_t_acc.append(temporal_accuracy(b_chunks[0].version_id, gt_ver))
                except Exception as e:
                    logger.warning("Comparison eval error for %s: %s", intent, e)

            improvement = (
                (sum(temporal_r1) / len(temporal_r1) - sum(baseline_r1) / len(baseline_r1))
                if temporal_r1 and baseline_r1 else 0.0
            )

            results[intent] = {
                "temporal_rag_rouge_1": aggregate_metrics(temporal_r1),
                "baseline_rouge_1": aggregate_metrics(baseline_r1),
                "temporal_rag_temporal_accuracy": aggregate_metrics(temporal_t_acc),
                "baseline_temporal_accuracy": aggregate_metrics(baseline_t_acc),
                "improvement": round(improvement, 4),
                "n_evaluated": len(temporal_r1),
            }

        return results
