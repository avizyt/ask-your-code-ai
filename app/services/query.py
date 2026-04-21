from __future__ import annotations

from collections import OrderedDict
from time import perf_counter
from uuid import uuid4

import httpx

from app.core.config import Settings
from app.core.exceptions import (
    AppError,
    ExternalDependencyError,
    QueryExecutionError,
    ResourceNotFoundError,
)
from app.graph.workflow import build_query_graph
from app.models.graph import AgentGraphState
from app.models.query import QueryRequest, QueryResponse
from app.services.llm import ChatCompletionClient, build_chat_completion_client
from app.services.symbols import RepositorySymbolLookup
from app.storage.manifest import JsonManifestStore
from app.storage.observability import SQLiteObservabilityStore
from app.storage.vector_store import VectorStore, build_vector_store


class RepositoryQueryService:
    def __init__(
        self,
        vector_store: VectorStore,
        completion_client: ChatCompletionClient,
        settings: Settings,
        symbol_lookup: RepositorySymbolLookup,
        manifest_store: JsonManifestStore,
        observability_store: SQLiteObservabilityStore | None = None,
    ) -> None:
        self.settings = settings
        self.manifest_store = manifest_store
        self.observability_store = observability_store
        self.graph = build_query_graph(
            settings=settings,
            vector_store=vector_store,
            completion_client=completion_client,
            symbol_lookup=symbol_lookup,
        )

    def query(self, request: QueryRequest) -> QueryResponse:
        request_id = str(uuid4())
        start = perf_counter()
        resolved_repo_name = self._resolve_repo_name(request)
        state_input = AgentGraphState(
            query=request.query,
            repo_id=resolved_repo_name,
            metrics={
                "request_id": request_id,
                "top_k": request.top_k or self.settings.retrieval_top_k,
                "chat_provider": self.settings.chat_provider,
                "chat_model": self.settings.chat_model,
            },
        )
        try:
            result = self.graph.invoke(state_input.model_dump(mode="python"))
            final_state = AgentGraphState(**result)
        except AppError:
            raise
        except httpx.HTTPError as exc:
            raise ExternalDependencyError(
                "Failed to reach the configured model provider.",
                details={
                    "provider": self.settings.chat_provider,
                    "model": self.settings.chat_model,
                    "reason": str(exc),
                },
            ) from exc
        except Exception as exc:
            raise QueryExecutionError(
                "The query workflow failed before it could complete.",
                details={"request_id": request_id, "reason": str(exc)},
            ) from exc
        final_state.metrics["latency_ms"] = round((perf_counter() - start) * 1000, 3)
        final_state.metrics["estimated_cost_usd"] = self._estimate_chat_cost(
            final_state.metrics.get("model_usage", {})
        )
        cited_file_paths = list(
            OrderedDict.fromkeys(citation.file_path for citation in final_state.citations)
        )
        if self.observability_store:
            try:
                self.observability_store.persist_query_run(
                request_id=request_id,
                repo_id=resolved_repo_name,
                query=request.query,
                answer=final_state.answer,
                metrics=final_state.metrics,
                    eval_results=final_state.eval_results,
                    chat_provider=self.settings.chat_provider,
                    chat_model=self.settings.chat_model,
                )
                self.observability_store.persist_node_events(
                    request_id=request_id,
                    node_logs=final_state.logs,
                )
            except Exception:
                # Observability persistence should not fail the query response path.
                pass

        return QueryResponse(
            request_id=request_id,
            repo_name=resolved_repo_name,
            query=request.query,
            plan=final_state.plan,
            analyzed_context=final_state.analyzed_context,
            dependency_context=final_state.dependency_context,
            answer=final_state.answer,
            cited_file_paths=cited_file_paths,
            citations=final_state.citations,
            retrieved_chunks=final_state.retrieved_chunks,
            metrics=final_state.metrics,
            eval_results=final_state.eval_results,
            logs=final_state.logs,
            errors=final_state.errors,
            chat_provider=self.settings.chat_provider,
            chat_model=self.settings.chat_model,
        )

    def _resolve_repo_name(self, request: QueryRequest) -> str:
        resolved = self.manifest_store.resolve_repo_name(
            repo_name=request.repo_name,
            local_path=request.local_path,
            allow_basename_fallback=False,
        )
        if not resolved:
            raise ResourceNotFoundError(
                "The selected repository has not been ingested yet.",
                details={
                    "repo_name": str(request.repo_name),
                    "local_path": str(request.local_path),
                },
            )
        return resolved

    def _estimate_chat_cost(self, usage: dict[str, object]) -> float:
        prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
        completion_tokens = int(usage.get("completion_tokens", 0) or 0)
        cost = (
            (prompt_tokens / 1000) * self.settings.chat_prompt_cost_per_1k_tokens
            + (completion_tokens / 1000) * self.settings.chat_completion_cost_per_1k_tokens
        )
        return round(cost, 8)


def build_query_service(settings: Settings) -> RepositoryQueryService:
    return build_query_service_with_store(
        settings=settings,
        observability_store=SQLiteObservabilityStore(settings.observability_db_path),
    )


def build_query_service_with_store(
    settings: Settings,
    observability_store: SQLiteObservabilityStore,
) -> RepositoryQueryService:
    manifest_store = JsonManifestStore(settings.manifest_dir)
    return RepositoryQueryService(
        vector_store=build_vector_store(settings),
        completion_client=build_chat_completion_client(settings),
        settings=settings,
        symbol_lookup=RepositorySymbolLookup(manifest_store),
        manifest_store=manifest_store,
        observability_store=observability_store,
    )
