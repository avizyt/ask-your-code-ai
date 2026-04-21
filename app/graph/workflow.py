from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from app.core.config import Settings
from app.graph.nodes import QueryGraphRuntime
from app.models.graph import AgentGraphState
from app.services.llm import ChatCompletionClient, build_chat_completion_client
from app.services.symbols import RepositorySymbolLookup
from app.storage.manifest import JsonManifestStore
from app.storage.vector_store import VectorStore, build_vector_store


def build_query_graph(
    settings: Settings,
    vector_store: VectorStore | None = None,
    completion_client: ChatCompletionClient | None = None,
    symbol_lookup: RepositorySymbolLookup | None = None,
) -> Any:
    runtime = QueryGraphRuntime(
        settings=settings,
        vector_store=vector_store or build_vector_store(settings),
        completion_client=completion_client or build_chat_completion_client(settings),
        symbol_lookup=symbol_lookup
        or RepositorySymbolLookup(JsonManifestStore(settings.manifest_dir)),
    )

    builder = StateGraph(AgentGraphState)
    builder.add_node("planner_node", runtime.planner_node)
    builder.add_node("retriever_node", runtime.retriever_node)
    builder.add_node("analyzer_node", runtime.analyzer_node)
    builder.add_node("dependency_tracer_node", runtime.dependency_tracer_node)
    builder.add_node("generator_node", runtime.generator_node)
    builder.add_node("evaluator_node", runtime.evaluator_node)
    builder.add_node("logger_node", runtime.logger_node)

    builder.add_edge(START, "planner_node")
    builder.add_edge("planner_node", "retriever_node")
    builder.add_edge("retriever_node", "analyzer_node")
    builder.add_edge("analyzer_node", "dependency_tracer_node")
    builder.add_edge("dependency_tracer_node", "generator_node")
    builder.add_edge("generator_node", "evaluator_node")
    builder.add_edge("evaluator_node", "logger_node")
    builder.add_edge("logger_node", END)

    return builder.compile()
