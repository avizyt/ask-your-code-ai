from __future__ import annotations

from collections import Counter, defaultdict
from statistics import mean
from uuid import uuid4

from app.evaluation.dataset import load_evaluation_dataset
from app.models.evaluation import (
    EvaluationCase,
    EvaluationCaseResult,
    EvaluationRunSummary,
    EvaluationTagSummary,
)
from app.models.query import QueryRequest
from app.services.query import RepositoryQueryService
from app.storage.observability import SQLiteObservabilityStore


class BenchmarkEvaluator:
    def __init__(
        self,
        query_service: RepositoryQueryService,
        observability_store: SQLiteObservabilityStore | None = None,
    ) -> None:
        self.query_service = query_service
        self.observability_store = observability_store

    def run(self, dataset_path: str) -> EvaluationRunSummary:
        cases = load_evaluation_dataset(dataset_path)
        results = [self._run_case(case) for case in cases]
        passed_cases = len([item for item in results if item.overall_pass])
        failed_cases = len(results) - passed_cases
        failure_reason_counts = dict(
            sorted(
                Counter(
                    reason for item in results for reason in item.failure_reasons
                ).items(),
                key=lambda item: (-item[1], item[0]),
            )
        )
        summary = EvaluationRunSummary(
            run_id=str(uuid4()),
            dataset_path=dataset_path,
            total_cases=len(results),
            passed_cases=passed_cases,
            failed_cases=failed_cases,
            pass_rate=round(passed_cases / len(results), 3) if results else 0.0,
            average_evidence_recall=round(mean([item.evidence_recall for item in results]), 3)
            if results
            else 0.0,
            average_citation_precision=round(mean([item.citation_precision for item in results]), 3)
            if results
            else 0.0,
            average_groundedness=round(mean([item.groundedness for item in results]), 3)
            if results
            else 0.0,
            average_answer_quality=round(mean([item.answer_quality for item in results]), 3)
            if results
            else 0.0,
            average_answer_match_score=round(
                mean([item.answer_match_score for item in results]),
                3,
            )
            if results
            else 0.0,
            average_latency_ms=round(mean([item.latency_ms for item in results]), 3)
            if results
            else 0.0,
            average_total_tokens=round(mean([item.total_tokens for item in results]), 3)
            if results
            else 0.0,
            failure_reason_counts=failure_reason_counts,
            tag_summaries=self._build_tag_summaries(results),
            action_items=self._build_action_items(failure_reason_counts),
            case_results=results,
        )
        if self.observability_store:
            self.observability_store.persist_evaluation_run(summary)
        return summary

    def _run_case(self, case: EvaluationCase) -> EvaluationCaseResult:
        response = self.query_service.query(
            QueryRequest(repo_name=case.repo_name, query=case.query)
        )
        matched_file_paths = self._intersection(
            response.cited_file_paths,
            case.expected_file_paths,
        )
        citation_symbols = [citation.qualified_name for citation in response.citations]
        matched_symbols = self._intersection(citation_symbols, case.expected_symbols)
        missing_file_paths = self._difference(case.expected_file_paths, matched_file_paths)
        missing_symbols = self._difference(case.expected_symbols, matched_symbols)
        unexpected_file_paths = self._intersection(
            response.cited_file_paths,
            case.forbidden_file_paths,
        )
        unexpected_symbols = self._intersection(
            citation_symbols,
            case.forbidden_symbols,
        )
        expected_targets = len(case.expected_file_paths) + len(case.expected_symbols)
        matched_targets = len(matched_file_paths) + len(matched_symbols)
        generated_targets = len(response.cited_file_paths) + len(citation_symbols)
        evidence_recall = matched_targets / max(expected_targets, 1)
        citation_precision = matched_targets / max(generated_targets, 1)
        groundedness = float(response.eval_results.get("groundedness", 0.0))
        answer_quality = float(response.eval_results.get("answer_quality", 0.0))
        answer_text = response.answer.lower()
        missing_answer_phrases = [
            phrase
            for phrase in case.expected_answer_contains_all
            if phrase.lower() not in answer_text
        ]
        missing_answer_any_group: list[str] = []
        if case.expected_answer_contains_any and not any(
            phrase.lower() in answer_text for phrase in case.expected_answer_contains_any
        ):
            missing_answer_any_group = list(case.expected_answer_contains_any)
        forbidden_answer_hits = [
            phrase
            for phrase in case.forbidden_answer_contains
            if phrase.lower() in answer_text
        ]
        answer_match_score = self._compute_answer_match_score(
            case=case,
            missing_answer_phrases=missing_answer_phrases,
            missing_answer_any_group=missing_answer_any_group,
            forbidden_answer_hits=forbidden_answer_hits,
        )
        failure_reasons = self._collect_failure_reasons(
            missing_file_paths=missing_file_paths,
            missing_symbols=missing_symbols,
            unexpected_file_paths=unexpected_file_paths,
            unexpected_symbols=unexpected_symbols,
            missing_answer_phrases=missing_answer_phrases,
            missing_answer_any_group=missing_answer_any_group,
            forbidden_answer_hits=forbidden_answer_hits,
            groundedness=groundedness,
            minimum_groundedness=case.minimum_groundedness,
            answer_quality=answer_quality,
            minimum_answer_quality=case.minimum_answer_quality,
        )
        return EvaluationCaseResult(
            case_id=case.case_id,
            repo_name=case.repo_name,
            query=case.query,
            request_id=response.request_id,
            tags=list(case.tags),
            difficulty=case.difficulty,
            matched_file_paths=matched_file_paths,
            matched_symbols=matched_symbols,
            missing_file_paths=missing_file_paths,
            missing_symbols=missing_symbols,
            unexpected_file_paths=unexpected_file_paths,
            unexpected_symbols=unexpected_symbols,
            missing_answer_phrases=missing_answer_phrases,
            missing_answer_any_group=missing_answer_any_group,
            forbidden_answer_hits=forbidden_answer_hits,
            evidence_recall=round(evidence_recall, 3),
            citation_precision=round(citation_precision, 3),
            groundedness=groundedness,
            answer_quality=answer_quality,
            answer_match_score=answer_match_score,
            latency_ms=float(response.metrics.get("latency_ms", 0.0) or 0.0),
            total_tokens=int(
                response.metrics.get("model_usage", {}).get("total_tokens", 0) or 0
            ),
            retrieved_chunk_count=len(response.retrieved_chunks),
            overall_pass=not failure_reasons,
            failure_reasons=failure_reasons,
        )

    def _build_tag_summaries(
        self,
        results: list[EvaluationCaseResult],
    ) -> list[EvaluationTagSummary]:
        grouped: dict[str, list[EvaluationCaseResult]] = defaultdict(list)
        for item in results:
            for tag in item.tags:
                grouped[tag].append(item)

        summaries: list[EvaluationTagSummary] = []
        for tag, items in grouped.items():
            passed_cases = len([item for item in items if item.overall_pass])
            summaries.append(
                EvaluationTagSummary(
                    tag=tag,
                    total_cases=len(items),
                    passed_cases=passed_cases,
                    failed_cases=len(items) - passed_cases,
                    pass_rate=round(passed_cases / len(items), 3) if items else 0.0,
                    average_evidence_recall=round(
                        mean([item.evidence_recall for item in items]),
                        3,
                    ),
                    average_citation_precision=round(
                        mean([item.citation_precision for item in items]),
                        3,
                    ),
                    average_groundedness=round(
                        mean([item.groundedness for item in items]),
                        3,
                    ),
                    average_answer_quality=round(
                        mean([item.answer_quality for item in items]),
                        3,
                    ),
                    average_answer_match_score=round(
                        mean([item.answer_match_score for item in items]),
                        3,
                    ),
                )
            )
        summaries.sort(key=lambda item: item.tag)
        return summaries

    def _build_action_items(self, failure_reason_counts: dict[str, int]) -> list[str]:
        if not failure_reason_counts:
            return ["No benchmark failures detected."]

        action_map = {
            "missing_expected_file": "Improve retrieval coverage for the required files. Consider broader chunk recall or dependency-aware expansion.",
            "missing_expected_symbol": "Improve symbol-level retrieval and cross-reference tracing so the expected definitions are surfaced more reliably.",
            "cited_forbidden_file": "Reduce noisy citations from irrelevant files. Reranking or stricter citation selection would help.",
            "cited_forbidden_symbol": "Tighten citation filtering so unrelated symbols are not attributed in answers.",
            "answer_missing_required_phrase": "Strengthen answer grounding and synthesis so required implementation details appear in the final answer.",
            "answer_missing_any_phrase_group": "The answer is too generic. Add prompting or post-checks that force at least one concrete expected detail.",
            "answer_contains_forbidden_phrase": "The generator is introducing forbidden or misleading language. Tighten prompt constraints and answer validation.",
            "low_groundedness": "Groundedness is below the benchmark threshold. Revisit context trimming, citation use, or hallucination controls.",
            "low_answer_quality": "Answer quality is below the benchmark threshold. Improve synthesis quality or rerank context before generation.",
        }
        items: list[str] = []
        for reason, count in list(failure_reason_counts.items())[:5]:
            guidance = action_map.get(reason, "Investigate this failure cluster in the detailed case results.")
            items.append(f"{reason} ({count} cases): {guidance}")
        return items

    def _compute_answer_match_score(
        self,
        case: EvaluationCase,
        missing_answer_phrases: list[str],
        missing_answer_any_group: list[str],
        forbidden_answer_hits: list[str],
    ) -> float:
        checks_total = (
            len(case.expected_answer_contains_all)
            + (1 if case.expected_answer_contains_any else 0)
            + len(case.forbidden_answer_contains)
        )
        if checks_total == 0:
            return 1.0

        checks_failed = (
            len(missing_answer_phrases)
            + (1 if missing_answer_any_group else 0)
            + len(forbidden_answer_hits)
        )
        return round(max(0.0, 1.0 - (checks_failed / checks_total)), 3)

    def _collect_failure_reasons(
        self,
        *,
        missing_file_paths: list[str],
        missing_symbols: list[str],
        unexpected_file_paths: list[str],
        unexpected_symbols: list[str],
        missing_answer_phrases: list[str],
        missing_answer_any_group: list[str],
        forbidden_answer_hits: list[str],
        groundedness: float,
        minimum_groundedness: float,
        answer_quality: float,
        minimum_answer_quality: float,
    ) -> list[str]:
        reasons: list[str] = []
        if missing_file_paths:
            reasons.append("missing_expected_file")
        if missing_symbols:
            reasons.append("missing_expected_symbol")
        if unexpected_file_paths:
            reasons.append("cited_forbidden_file")
        if unexpected_symbols:
            reasons.append("cited_forbidden_symbol")
        if missing_answer_phrases:
            reasons.append("answer_missing_required_phrase")
        if missing_answer_any_group:
            reasons.append("answer_missing_any_phrase_group")
        if forbidden_answer_hits:
            reasons.append("answer_contains_forbidden_phrase")
        if groundedness < minimum_groundedness:
            reasons.append("low_groundedness")
        if answer_quality < minimum_answer_quality:
            reasons.append("low_answer_quality")
        return reasons

    def _intersection(self, actual: list[str], expected: list[str]) -> list[str]:
        expected_set = set(expected)
        return [value for value in actual if value in expected_set]

    def _difference(self, expected: list[str], matched: list[str]) -> list[str]:
        matched_set = set(matched)
        return [value for value in expected if value not in matched_set]
