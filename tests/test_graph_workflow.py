from __future__ import annotations

from app.core.config import Settings
from app.graph.workflow import build_query_graph
from app.models.graph import AgentGraphState
from tests.test_doubles import FakeChatCompletionClient, FakeVectorStore


def test_query_graph_executes_all_nodes_in_order() -> None:
    settings = Settings(vector_store_backend="noop")
    graph = build_query_graph(
        settings=settings,
        vector_store=FakeVectorStore(),
        completion_client=FakeChatCompletionClient("Graph answer."),
    )

    result = graph.invoke(
        AgentGraphState(
            query="Where is add implemented?",
            repo_id="tiny-repo",
            metrics={"top_k": 4},
        ).model_dump(mode="python")
    )
    final_state = AgentGraphState(**result)

    assert [entry["node"] for entry in final_state.logs] == [
        "planner_node",
        "retriever_node",
        "analyzer_node",
        "dependency_tracer_node",
        "generator_node",
        "evaluator_node",
        "logger_node",
    ]
    assert final_state.answer == "Graph answer."
    assert final_state.eval_results["retrieval_relevance"] >= 0.0
    assert final_state.metrics["completed"] is True
