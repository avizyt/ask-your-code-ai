from __future__ import annotations

from collections import OrderedDict
from datetime import datetime, timezone
from time import perf_counter
from typing import Any

from app.core.config import Settings
from app.models.graph import AgentGraphState
from app.models.query import RetrievedChunk
from app.services.llm import ChatCompletionClient, ChatMessage
from app.services.retrieval import RetrievalQualityEngine
from app.services.symbols import RepositorySymbolLookup
from app.storage.vector_store import VectorStore


class QueryGraphRuntime:
    def __init__(
        self,
        settings: Settings,
        vector_store: VectorStore,
        completion_client: ChatCompletionClient,
        symbol_lookup: RepositorySymbolLookup,
    ) -> None:
        self.settings = settings
        self.vector_store = vector_store
        self.completion_client = completion_client
        self.symbol_lookup = symbol_lookup
        self.retrieval_engine = RetrievalQualityEngine(
            symbol_lookup=symbol_lookup,
            max_citations=settings.retrieval_max_citations,
            expansion_limit=settings.retrieval_expansion_limit,
        )

    def planner_node(self, state: AgentGraphState) -> dict[str, Any]:
        start = perf_counter()
        plan = [
            "Identify the architectural intent of the question.",
            f"Retrieve the top {self.settings.retrieval_top_k} relevant code chunks.",
            "Analyze the retrieved code context and summarize key evidence.",
            "Trace lightweight dependency context from retrieved symbols and imports.",
            "Generate an answer grounded in the retrieved evidence with citations.",
            "Evaluate retrieval quality and groundedness heuristically.",
        ]
        return self._finalize_node(
            state=state,
            node_name="planner_node",
            updates={"plan": plan},
            started_at=start,
            details={"plan_steps": len(plan)},
        )

    def retriever_node(self, state: AgentGraphState) -> dict[str, Any]:
        start = perf_counter()
        top_k = int(state.metrics.get("top_k", self.settings.retrieval_top_k))
        initial_k = max(top_k, self.settings.retrieval_initial_k)
        retrieved_chunks = self.vector_store.query_chunks(
            repo_name=state.repo_id,
            query_text=state.query,
            limit=initial_k,
        )
        selection = self.retrieval_engine.select_chunks(
            repo_name=state.repo_id,
            query=state.query,
            retrieved_chunks=retrieved_chunks,
            top_k=top_k,
        )
        return self._finalize_node(
            state=state,
            node_name="retriever_node",
            updates={
                "retrieved_chunks": selection.chunks,
                "citations": selection.citations,
            },
            started_at=start,
            details={
                "retrieved_chunk_count": len(selection.chunks),
                "citation_count": len(selection.citations),
                **selection.debug,
            },
        )

    def analyzer_node(self, state: AgentGraphState) -> dict[str, Any]:
        start = perf_counter()
        if not state.retrieved_chunks:
            analyzed_context = "No retrieved code chunks were available to analyze."
        else:
            summaries: list[str] = []
            for chunk in state.retrieved_chunks:
                summary = (
                    f"{chunk.metadata.qualified_name} "
                    f"({chunk.metadata.symbol_type}) in {chunk.metadata.file_path} "
                    f"lines {chunk.metadata.start_line}-{chunk.metadata.end_line}"
                )
                summaries.append(summary)
            analyzed_context = "Relevant code evidence:\n- " + "\n- ".join(summaries)

        return self._finalize_node(
            state=state,
            node_name="analyzer_node",
            updates={"analyzed_context": analyzed_context},
            started_at=start,
            details={"summary_count": len(state.retrieved_chunks)},
        )

    def dependency_tracer_node(self, state: AgentGraphState) -> dict[str, Any]:
        start = perf_counter()
        dependency_trace = self.symbol_lookup.trace_dependencies(
            repo_name=state.repo_id,
            retrieved_chunks=state.retrieved_chunks,
        )
        unique_imports = sorted(
            {
                imported_symbol
                for chunk in state.retrieved_chunks
                for imported_symbol in chunk.metadata.imports
            }
        )
        unique_symbols = list(
            OrderedDict.fromkeys(
                chunk.metadata.qualified_name for chunk in state.retrieved_chunks
            )
        )
        files = list(
            OrderedDict.fromkeys(chunk.metadata.file_path for chunk in state.retrieved_chunks)
        )
        dependency_context = {
            "files": files,
            "symbols": unique_symbols,
            "imports": unique_imports,
            "referenced_symbols": list(
                OrderedDict.fromkeys(
                    symbol
                    for chunk in state.retrieved_chunks
                    for symbol in chunk.metadata.referenced_symbols
                )
            ),
            "parent_symbols": list(
                OrderedDict.fromkeys(
                    chunk.metadata.parent_symbol
                    for chunk in state.retrieved_chunks
                    if chunk.metadata.parent_symbol
                )
            ),
            "resolved_symbols": dependency_trace["resolved_symbols"],
            "resolved_symbol_count": dependency_trace["resolved_symbol_count"],
            "related_files": dependency_trace["related_files"],
            "related_symbol_names": dependency_trace["related_symbol_names"],
            "unresolved_symbols": dependency_trace["unresolved_symbols"],
        }
        return self._finalize_node(
            state=state,
            node_name="dependency_tracer_node",
            updates={"dependency_context": dependency_context},
            started_at=start,
            details={
                "files": len(files),
                "symbols": len(unique_symbols),
                "imports": len(unique_imports),
                "resolved_symbol_count": dependency_trace["resolved_symbol_count"],
            },
        )

    def generator_node(self, state: AgentGraphState) -> dict[str, Any]:
        start = perf_counter()
        if not state.retrieved_chunks:
            answer = (
                "I could not find any indexed chunks for that query in the selected "
                "repository. Re-ingest the repo or broaden the question."
            )
            usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        else:
            context_blocks = self._build_context_blocks(state.retrieved_chunks)
            completion = self.completion_client.complete(
                [
                    ChatMessage(
                        role="system",
                        content=(
                            "You are a codebase assistant. Answer only from the provided "
                            "retrieved code context. If the context is insufficient, say so. "
                            "Cite concrete file paths in the answer."
                        ),
                    ),
                    ChatMessage(
                        role="user",
                        content=(
                            f"Repository: {state.repo_id}\n"
                            f"Question: {state.query}\n\n"
                            f"Plan:\n- " + "\n- ".join(state.plan) + "\n\n"
                            f"Analyzed context:\n{state.analyzed_context}\n\n"
                            f"Dependency context:\n{state.dependency_context}\n\n"
                            f"Retrieved code context:\n{context_blocks}"
                        ),
                    ),
                ]
            )
            answer = completion.text
            usage = completion.usage

        metrics = dict(state.metrics)
        metrics["model_usage"] = usage
        return self._finalize_node(
            state=state,
            node_name="generator_node",
            updates={
                "answer": answer,
                "metrics": metrics,
            },
            started_at=start,
            details={"answer_length": len(answer)},
        )

    def evaluator_node(self, state: AgentGraphState) -> dict[str, Any]:
        start = perf_counter()
        query_terms = {term.lower() for term in state.query.split() if term.strip()}
        matched_terms = 0
        searchable_text = " ".join(
            [
                chunk.content.lower() + " " + chunk.metadata.qualified_name.lower()
                for chunk in state.retrieved_chunks
            ]
        )
        for term in query_terms:
            if term in searchable_text:
                matched_terms += 1

        retrieval_relevance = (
            matched_terms / max(len(query_terms), 1)
            if state.retrieved_chunks
            else 0.0
        )
        groundedness = 1.0 if state.citations and state.answer else 0.0
        answer_quality = 1.0 if state.answer and "could not find" not in state.answer.lower() else 0.4

        eval_results = {
            "retrieval_relevance": round(retrieval_relevance, 3),
            "groundedness": groundedness,
            "answer_quality": answer_quality,
            "matched_query_terms": matched_terms,
        }
        return self._finalize_node(
            state=state,
            node_name="evaluator_node",
            updates={"eval_results": eval_results},
            started_at=start,
            details=eval_results,
        )

    def logger_node(self, state: AgentGraphState) -> dict[str, Any]:
        start = perf_counter()
        final_log = {
            "event": "graph_run_summary",
            "repo_id": state.repo_id,
            "query": state.query,
            "retrieved_chunks": len(state.retrieved_chunks),
            "citations": len(state.citations),
            "errors": len(state.errors),
        }
        metrics = dict(state.metrics)
        metrics["completed"] = True
        return self._finalize_node(
            state=state,
            node_name="logger_node",
            updates={"metrics": metrics},
            started_at=start,
            details=final_log,
        )

    def _build_context_blocks(self, chunks: list[RetrievedChunk]) -> str:
        context_blocks: list[str] = []
        total_chars = 0
        for index, chunk in enumerate(chunks, start=1):
            block = (
                f"[Chunk {index}]\n"
                f"File: {chunk.metadata.file_path}\n"
                f"Qualified name: {chunk.metadata.qualified_name}\n"
                f"Symbol type: {chunk.metadata.symbol_type}\n"
                f"Lines: {chunk.metadata.start_line}-{chunk.metadata.end_line}\n"
                f"Code:\n{chunk.content.strip()}\n"
            )
            if total_chars + len(block) > self.settings.retrieval_max_context_chars:
                break
            context_blocks.append(block)
            total_chars += len(block)
        return "\n".join(context_blocks)

    def _finalize_node(
        self,
        state: AgentGraphState,
        node_name: str,
        updates: dict[str, Any],
        started_at: float,
        details: dict[str, Any],
    ) -> dict[str, Any]:
        duration_ms = round((perf_counter() - started_at) * 1000, 3)
        logs = list(state.logs)
        logs.append(
            {
                "node": node_name,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "duration_ms": duration_ms,
                "details": details,
            }
        )
        metrics = dict(state.metrics)
        node_durations = dict(metrics.get("node_durations_ms", {}))
        node_durations[node_name] = duration_ms
        metrics["node_durations_ms"] = node_durations
        metrics["last_completed_node"] = node_name
        metrics["node_count"] = len(logs)
        metrics.update(updates.get("metrics", {}))
        result = dict(updates)
        result["logs"] = logs
        result["metrics"] = metrics
        return result
