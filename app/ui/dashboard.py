from __future__ import annotations

from typing import Any

import streamlit as st

from app.core.config import Settings, get_settings, reload_settings
from app.models.ingestion import IngestionRequest, IngestionSummary
from app.models.query import QueryRequest, QueryResponse
from app.services.ingestion import RepositoryIngestionService, build_ingestion_service
from app.services.observability import ObservabilityQueryService
from app.services.query import RepositoryQueryService, build_query_service_with_store
from app.storage.manifest import JsonManifestStore
from app.storage.observability import SQLiteObservabilityStore
from app.ui.helpers import (
    compact_path,
    extract_recent_request_ids,
    format_metric_value,
    format_repo_option,
    format_token_value,
    safe_float,
    safe_int,
    summarize_dependency_context,
)


@st.cache_resource(show_spinner=False)
def get_ui_backend() -> dict[str, Any]:
    settings = get_settings()
    observability_store = SQLiteObservabilityStore(settings.observability_db_path)
    manifest_store = JsonManifestStore(settings.manifest_dir)
    return {
        "settings": settings,
        "manifest_store": manifest_store,
        "ingestion_service": build_ingestion_service(settings),
        "query_service": build_query_service_with_store(
            settings=settings,
            observability_store=observability_store,
        ),
        "observability_service": ObservabilityQueryService(observability_store),
    }


def render_app() -> None:
    st.set_page_config(
        page_title="Codebase Assistant",
        page_icon=":material/hub:",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _render_theme()
    _init_session_state()

    backend = get_ui_backend()
    settings: Settings = backend["settings"]
    manifest_store: JsonManifestStore = backend["manifest_store"]
    ingestion_service: RepositoryIngestionService = backend["ingestion_service"]
    query_service: RepositoryQueryService = backend["query_service"]
    observability_service: ObservabilityQueryService = backend["observability_service"]

    repositories = manifest_store.list_repositories()

    _render_sidebar(settings=settings, repositories=repositories)
    _render_header(settings=settings, repositories=repositories)

    tab_ingest, tab_query, tab_metrics, tab_experiments = st.tabs(
        ["Index", "Chat", "Metrics", "Benchmarks"]
    )

    with tab_ingest:
        _render_ingest_tab(
            repositories=repositories,
            ingestion_service=ingestion_service,
        )

    with tab_query:
        _render_query_tab(
            repositories=repositories,
            query_service=query_service,
            settings=settings,
        )

    with tab_metrics:
        _render_metrics_tab(observability_service=observability_service)

    with tab_experiments:
        _render_experiments_tab(observability_service=observability_service)


def _render_header(settings: Settings, repositories: list[dict[str, Any]]) -> None:
    st.markdown(
        """
        <div class="page-header">
          <div class="page-header-copy">
            <div class="page-kicker">Local-first code intelligence</div>
            <h1>Codebase Assistant</h1>
            <p>Index repositories, ask precise questions, and inspect retrieval quality.</p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    stat_columns = st.columns(4, gap="medium")
    _render_stat_card(
        stat_columns[0],
        "Indexed repos",
        str(len(repositories)),
        "Ready for querying",
    )
    _render_stat_card(
        stat_columns[1],
        "Chat model",
        settings.chat_model,
        settings.chat_provider.upper(),
    )
    _render_stat_card(
        stat_columns[2],
        "Embedding model",
        settings.embedding_model,
        settings.embedding_provider.upper(),
    )
    _render_stat_card(
        stat_columns[3],
        "Top-K default",
        str(settings.retrieval_top_k),
        "Retrieval depth",
    )


def _render_sidebar(settings: Settings, repositories: list[dict[str, Any]]) -> None:
    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
              <div class="sidebar-kicker">Control Center</div>
              <h3>Workspace</h3>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if st.button("Reload Config & Data", use_container_width=True):
            reload_settings()
            get_ui_backend.clear()
            st.cache_data.clear()
            st.rerun()

        st.markdown("##### Active Stack")
        st.markdown(
            _sidebar_runtime_card("Chat", settings.chat_model, settings.chat_provider.upper()),
            unsafe_allow_html=True,
        )
        st.markdown(
            _sidebar_runtime_card(
                "Embedding",
                settings.embedding_model,
                settings.embedding_provider.upper(),
            ),
            unsafe_allow_html=True,
        )

        with st.expander("Storage", expanded=False):
            st.code(str(settings.chroma_persist_dir), language="text")
            st.code(str(settings.manifest_dir), language="text")
            st.code(str(settings.observability_db_path), language="text")

        st.markdown("##### Indexed Repositories")
        if not repositories:
            st.info("No repositories indexed yet.")
        else:
            for repo in repositories[:10]:
                st.markdown(
                    _repo_card_markup(
                        repo=repo,
                        selected=repo.get("repo_name") == st.session_state.selected_repo_name,
                        compact=True,
                    ),
                    unsafe_allow_html=True,
                )


def _render_ingest_tab(
    repositories: list[dict[str, Any]],
    ingestion_service: RepositoryIngestionService,
) -> None:
    intro_col, stats_col = st.columns([1.6, 1.0], gap="large")
    with intro_col:
        st.markdown("### Index A Repository")
        st.caption("Point to any local Python repository and refresh its index.")
    with stats_col:
        st.markdown("### Catalog")
        st.caption(f"{len(repositories)} indexed repositories")

    form_col, list_col = st.columns([1.1, 1.2], gap="large")

    with form_col:
        with st.container(border=True):
            st.markdown("#### Repository Source")
            with st.form("ingest-form", clear_on_submit=False):
                repo_path = st.text_input(
                    "Repository path",
                    value=st.session_state.repo_path_input,
                    placeholder=r"C:\Users\Avijit\Documents\Devs\quant-llm",
                )
                repo_name = st.text_input(
                    "Display name",
                    value=st.session_state.repo_name_input,
                    placeholder="Optional",
                )
                persist_vectors = st.checkbox(
                    "Persist vectors to Chroma",
                    value=st.session_state.persist_vectors,
                )
                submitted = st.form_submit_button("Index repository", use_container_width=True)

            if submitted:
                st.session_state.repo_path_input = repo_path
                st.session_state.repo_name_input = repo_name
                st.session_state.persist_vectors = persist_vectors
                try:
                    summary = ingestion_service.ingest(
                        IngestionRequest(
                            local_path=repo_path,
                            repo_name=repo_name or None,
                            persist_vectors=persist_vectors,
                        )
                    )
                except Exception as exc:
                    st.error(str(exc))
                else:
                    st.session_state.last_ingestion = summary.model_dump(mode="json")
                    st.session_state.selected_repo_path = summary.repo_path
                    st.session_state.selected_repo_name = summary.repo_name
                    get_ui_backend.clear()
                    st.success(f"Indexed {summary.repo_name}")
                    st.rerun()

        if st.session_state.last_ingestion:
            with st.container(border=True):
                st.markdown("#### Latest Run")
                _render_ingestion_summary(st.session_state.last_ingestion)

    with list_col:
        filter_text = st.text_input(
            "Filter repositories",
            value=st.session_state.repo_filter_text,
            placeholder="Search by name or path",
            key="repo-filter-input",
        )
        st.session_state.repo_filter_text = filter_text
        filtered_repositories = _filter_repositories(repositories, filter_text)
        if not filtered_repositories:
            st.info("No repositories match this filter.")
        else:
            grid_columns = st.columns(2, gap="medium")
            for index, repo in enumerate(filtered_repositories):
                with grid_columns[index % 2]:
                    st.markdown(
                        _repo_card_markup(
                            repo=repo,
                            selected=repo.get("repo_name") == st.session_state.selected_repo_name,
                        ),
                        unsafe_allow_html=True,
                    )


def _render_query_tab(
    repositories: list[dict[str, Any]],
    query_service: RepositoryQueryService,
    settings: Settings,
) -> None:
    st.markdown("### Ask The Codebase")

    control_col, summary_col = st.columns([1.35, 0.9], gap="large")
    reference_mode = st.radio(
        "Query target",
        options=["Indexed repository", "Local path"],
        horizontal=True,
        label_visibility="collapsed",
    )

    selected_repo_name = ""
    selected_repo_path = ""

    with control_col:
        with st.container(border=True):
            with st.form("query-form", clear_on_submit=False):
                if reference_mode == "Indexed repository":
                    if repositories:
                        selected_label = st.selectbox(
                            "Repository",
                            options=[format_repo_option(repo) for repo in repositories],
                            index=_default_repo_index(repositories),
                            key="query_repo_selection",
                        )
                        selected_repo = next(
                            repo
                            for repo in repositories
                            if format_repo_option(repo) == selected_label
                        )
                        selected_repo_name = str(selected_repo["repo_name"])
                        selected_repo_path = str(selected_repo["repo_path"])
                    else:
                        st.info("Index a repository first.")
                else:
                    selected_repo_path = st.text_input(
                        "Repository path",
                        value=st.session_state.selected_repo_path
                        or st.session_state.repo_path_input,
                        placeholder=r"C:\Users\Avijit\Documents\Devs\quant-llm",
                        key="query_local_path",
                    )

                query_text = st.text_area(
                    "Question",
                    value=st.session_state.query_input,
                    height=140,
                    placeholder="Where is the FastAPI app created and how is it configured?",
                    key="query_text_input",
                )
                option_col, submit_col = st.columns([1.2, 0.8], gap="medium")
                with option_col:
                    top_k = st.slider(
                        "Retrieved chunks",
                        min_value=2,
                        max_value=12,
                        value=int(settings.retrieval_top_k),
                        key="query_top_k_slider",
                    )
                with submit_col:
                    st.markdown("<div class='button-spacer'></div>", unsafe_allow_html=True)
                    submitted = st.form_submit_button("Run query", use_container_width=True)

            if submitted:
                st.session_state.query_input = query_text
                st.session_state.last_query_response = None
                st.session_state.last_query_error = ""
                try:
                    response = query_service.query(
                        QueryRequest(
                            repo_name=selected_repo_name or None,
                            local_path=selected_repo_path or None,
                            query=query_text,
                            top_k=top_k,
                        )
                    )
                except Exception as exc:
                    st.session_state.last_query_error = str(exc)
                else:
                    st.session_state.last_query_response = response.model_dump(mode="json")
                    st.session_state.selected_repo_name = response.repo_name
                    if selected_repo_path:
                        st.session_state.selected_repo_path = selected_repo_path
                    st.session_state.last_query_error = ""
                    st.session_state.last_query_request_id = response.request_id
                    st.rerun()

    with summary_col:
        with st.container(border=True):
            st.markdown("#### Target")
            if reference_mode == "Indexed repository" and selected_repo_name:
                st.markdown(
                    _mini_info_card(
                        "Repository",
                        selected_repo_name,
                        compact_path(selected_repo_path, keep_parts=4),
                    ),
                    unsafe_allow_html=True,
                )
            elif selected_repo_path:
                st.markdown(
                    _mini_info_card(
                        "Local path",
                        compact_path(selected_repo_path, keep_parts=4),
                        "Path-based resolution",
                    ),
                    unsafe_allow_html=True,
                )
            else:
                st.caption("Choose a target to run a query.")

            st.markdown("#### Query Defaults")
            st.markdown(
                _mini_info_card(
                    "Model",
                    settings.chat_model,
                    f"{settings.chat_provider.upper()} chat",
                ),
                unsafe_allow_html=True,
            )
            st.markdown(
                _mini_info_card(
                    "Retrieval",
                    str(settings.retrieval_top_k),
                    "Default chunk depth",
                ),
                unsafe_allow_html=True,
            )

    if st.session_state.last_query_error:
        st.error(st.session_state.last_query_error)

    if st.session_state.last_query_response:
        _render_query_response(st.session_state.last_query_response)


def _render_metrics_tab(observability_service: ObservabilityQueryService) -> None:
    st.markdown("### Query Metrics")
    metrics = observability_service.get_metrics().model_dump(mode="json")
    summary = metrics["summary"]

    metric_columns = st.columns(4, gap="medium")
    _render_stat_card(
        metric_columns[0],
        "Queries",
        str(safe_int(summary.get("total_queries"))),
        "Recorded runs",
    )
    _render_stat_card(
        metric_columns[1],
        "Avg latency",
        format_metric_value(summary.get("average_latency_ms"), suffix=" ms"),
        "End-to-end",
    )
    _render_stat_card(
        metric_columns[2],
        "Avg tokens",
        format_token_value(summary.get("average_total_tokens")),
        "Prompt + completion",
    )
    _render_stat_card(
        metric_columns[3],
        "Est. cost",
        f"${safe_float(summary.get('total_estimated_cost_usd')):.6f}",
        "Accumulated",
    )

    list_col, detail_col = st.columns([1.15, 0.95], gap="large")
    with list_col:
        st.markdown("#### Recent queries")
        recent_queries = summary.get("recent_queries", [])
        if recent_queries:
            rows = [
                {
                    "Request": row["request_id"][:8],
                    "Repository": row["repo_id"],
                    "Query": row["query"],
                    "Latency (ms)": round(safe_float(row["latency_ms"]), 1),
                    "Tokens": safe_int(row["total_tokens"]),
                    "Cost": round(safe_float(row["estimated_cost_usd"]), 6),
                }
                for row in recent_queries
            ]
            st.dataframe(rows, use_container_width=True, hide_index=True)
        else:
            st.info("No query runs recorded yet.")

    with detail_col:
        st.markdown("#### Node execution")
        request_ids = extract_recent_request_ids(metrics)
        if request_ids:
            selected_request_id = st.selectbox(
                "Request",
                options=request_ids,
                format_func=lambda item: item[:8],
            )
            request_details = observability_service.get_metrics(
                request_ids=[selected_request_id]
            ).model_dump(mode="json")
            events = request_details["request_details"].get(selected_request_id, [])
            if events:
                for event in events:
                    st.markdown(
                        _node_event_card_markup(event),
                        unsafe_allow_html=True,
                    )
        else:
            st.caption("Run a query to inspect node timings.")


def _render_experiments_tab(observability_service: ObservabilityQueryService) -> None:
    st.markdown("### Benchmark Runs")
    experiments = observability_service.get_experiments().model_dump(mode="json")
    benchmark_runs = experiments.get("benchmark_runs", [])
    recent_case_results = experiments.get("recent_case_results", [])

    if benchmark_runs:
        latest = benchmark_runs[0]
        summary_columns = st.columns(4, gap="medium")
        _render_stat_card(
            summary_columns[0],
            "Pass rate",
            f"{safe_float(latest.get('pass_rate')) * 100:.0f}%",
            f"{safe_int(latest.get('passed_cases'))}/{safe_int(latest.get('total_cases'))} cases",
        )
        _render_stat_card(
            summary_columns[1],
            "Avg recall",
            format_metric_value(latest.get("average_evidence_recall"), decimals=2),
            "Expected evidence",
        )
        _render_stat_card(
            summary_columns[2],
            "Citation precision",
            format_metric_value(latest.get("average_citation_precision"), decimals=2),
            "Noise control",
        )
        _render_stat_card(
            summary_columns[3],
            "Avg latency",
            format_metric_value(latest.get("average_latency_ms"), suffix=" ms"),
            "Benchmark average",
        )

        action_col, failures_col = st.columns([1.1, 1.0], gap="large")
        with action_col:
            st.markdown("#### Action items")
            for item in latest.get("action_items", []):
                st.markdown(f"- {item}")
        with failures_col:
            st.markdown("#### Failure buckets")
            failure_reason_counts = latest.get("failure_reason_counts", {})
            if failure_reason_counts:
                rows = [
                    {"Reason": reason, "Cases": count}
                    for reason, count in failure_reason_counts.items()
                ]
                st.dataframe(rows, use_container_width=True, hide_index=True)
            else:
                st.caption("No benchmark failures detected.")
    else:
        st.info("No benchmark runs recorded yet.")

    st.markdown("#### Benchmark history")
    if benchmark_runs:
        st.dataframe(benchmark_runs, use_container_width=True, hide_index=True)

    st.markdown("#### Recent failing or recent cases")
    if recent_case_results:
        case_rows = [
            {
                "Case": row["case_id"],
                "Repo": row["repo_name"],
                "Difficulty": row.get("difficulty", "medium"),
                "Pass": row.get("overall_pass", True),
                "Recall": row.get("evidence_recall", 0.0),
                "Precision": row.get("citation_precision", 0.0),
                "Failures": ", ".join(row.get("failure_reasons", [])),
            }
            for row in recent_case_results[:12]
        ]
        st.dataframe(case_rows, use_container_width=True, hide_index=True)
    else:
        st.caption("Run the benchmark CLI to populate this view.")


def _render_ingestion_summary(summary_payload: dict[str, Any]) -> None:
    summary = IngestionSummary(**summary_payload)
    columns = st.columns(3, gap="medium")
    _render_stat_card(columns[0], "Files", str(summary.python_files_scanned), "Scanned")
    _render_stat_card(columns[1], "Chunks", str(summary.chunks_created), "Indexed")
    _render_stat_card(columns[2], "Parse errors", str(summary.files_with_parse_errors), "Detected")
    st.caption(compact_path(summary.repo_path, keep_parts=5))
    if summary.parse_errors:
        with st.expander("Parse errors", expanded=False):
            st.dataframe(summary.parse_errors, use_container_width=True, hide_index=True)


def _render_query_response(response_payload: dict[str, Any]) -> None:
    response = QueryResponse(**response_payload)
    st.markdown("### Response")

    with st.container(border=True):
        st.markdown(
            _response_header_markup(
                repo_name=response.repo_name,
                request_id=response.request_id,
                provider=response.chat_provider,
                model=response.chat_model,
            ),
            unsafe_allow_html=True,
        )
        st.markdown(response.answer)

    metric_columns = st.columns(4, gap="medium")
    _render_stat_card(
        metric_columns[0],
        "Retrieved",
        str(len(response.retrieved_chunks)),
        "Chunks",
    )
    _render_stat_card(
        metric_columns[1],
        "Latency",
        format_metric_value(response.metrics.get("latency_ms"), suffix=" ms"),
        "End-to-end",
    )
    _render_stat_card(
        metric_columns[2],
        "Tokens",
        format_token_value(response.metrics.get("model_usage", {}).get("total_tokens")),
        "Total usage",
    )
    _render_stat_card(
        metric_columns[3],
        "Groundedness",
        format_metric_value(response.eval_results.get("groundedness"), decimals=2),
        "Eval score",
    )

    tab_summary, tab_evidence, tab_logs = st.tabs(["Summary", "Evidence", "Logs"])

    with tab_summary:
        summary_col, dependency_col = st.columns([1.1, 1.0], gap="large")
        with summary_col:
            st.markdown("#### Plan")
            for step in response.plan:
                st.markdown(f"- {step}")

            st.markdown("#### Citations")
            citation_rows = [
                {
                    "Symbol": citation.qualified_name,
                    "File": citation.file_path,
                    "Lines": f"{citation.start_line}-{citation.end_line}",
                }
                for citation in response.citations
            ]
            if citation_rows:
                st.dataframe(citation_rows, use_container_width=True, hide_index=True)
            else:
                st.caption("No citations returned.")

        with dependency_col:
            st.markdown("#### Dependency signal")
            cards = st.columns(2, gap="small")
            for index, item in enumerate(summarize_dependency_context(response.dependency_context)):
                with cards[index % 2]:
                    st.markdown(
                        f"<div class='mini-signal'>{item}</div>",
                        unsafe_allow_html=True,
                    )
            with st.expander("Raw dependency payload", expanded=False):
                st.json(response.dependency_context)

    with tab_evidence:
        if not response.retrieved_chunks:
            st.info("No chunks retrieved.")
        for index, chunk in enumerate(response.retrieved_chunks, start=1):
            title = (
                f"{index}. {chunk.metadata.qualified_name} "
                f"({chunk.metadata.file_path}:{chunk.metadata.start_line}-{chunk.metadata.end_line})"
            )
            with st.expander(title, expanded=index == 1):
                st.caption(f"Distance {safe_float(chunk.distance):.3f}")
                st.code(chunk.content, language="python")

    with tab_logs:
        log_col, eval_col = st.columns([1.15, 0.85], gap="large")
        with log_col:
            st.markdown("#### Node log")
            st.dataframe(response.logs, use_container_width=True, hide_index=True)
        with eval_col:
            st.markdown("#### Evaluation")
            st.json(response.eval_results)


def _render_stat_card(column, label: str, value: str, detail: str) -> None:  # type: ignore[no-untyped-def]
    with column:
        st.markdown(
            f"""
            <div class="stat-card">
              <div class="stat-label">{label}</div>
              <div class="stat-value">{value}</div>
              <div class="stat-detail">{detail}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _repo_card_markup(
    repo: dict[str, Any],
    *,
    selected: bool = False,
    compact: bool = False,
) -> str:
    repo_name = str(repo.get("repo_name", "unknown"))
    chunks_created = safe_int(repo.get("chunks_created"))
    parse_errors = safe_int(repo.get("files_with_parse_errors"))
    repo_path = compact_path(str(repo.get("repo_path", "")), keep_parts=4 if compact else 5)
    selected_class = " repo-card-selected" if selected else ""
    compact_class = " repo-card-compact" if compact else ""
    return f"""
    <div class="repo-card{selected_class}{compact_class}">
      <div class="repo-card-top">
        <div class="repo-card-name">{repo_name}</div>
        <div class="repo-chip">{chunks_created} chunks</div>
      </div>
      <div class="repo-card-meta">{parse_errors} parse errors</div>
      <div class="repo-card-path">{repo_path}</div>
    </div>
    """


def _sidebar_runtime_card(label: str, value: str, detail: str) -> str:
    return f"""
    <div class="runtime-card">
      <div class="runtime-label">{label}</div>
      <div class="runtime-value">{value}</div>
      <div class="runtime-detail">{detail}</div>
    </div>
    """


def _mini_info_card(label: str, value: str, detail: str) -> str:
    return f"""
    <div class="mini-info-card">
      <div class="mini-info-label">{label}</div>
      <div class="mini-info-value">{value}</div>
      <div class="mini-info-detail">{detail}</div>
    </div>
    """


def _response_header_markup(
    repo_name: str,
    request_id: str,
    provider: str,
    model: str,
) -> str:
    return f"""
    <div class="response-head">
      <div>
        <div class="response-kicker">Repository</div>
        <div class="response-title">{repo_name}</div>
      </div>
      <div class="response-meta-group">
        <span class="response-chip">{provider.upper()}</span>
        <span class="response-chip">{model}</span>
        <span class="response-chip">{request_id[:8]}</span>
      </div>
    </div>
    """


def _node_event_card_markup(event: dict[str, Any]) -> str:
    details = ", ".join(
        f"{key}: {value}" for key, value in (event.get("details") or {}).items()
    )
    return f"""
    <div class="node-card">
      <div class="node-card-top">
        <div class="node-name">{event.get("node", "node")}</div>
        <div class="node-duration">{safe_float(event.get("duration_ms")):.1f} ms</div>
      </div>
      <div class="node-time">{event.get("timestamp", "")}</div>
      <div class="node-details">{details or "No extra details"}</div>
    </div>
    """


def _filter_repositories(
    repositories: list[dict[str, Any]],
    filter_text: str,
) -> list[dict[str, Any]]:
    needle = filter_text.strip().lower()
    if not needle:
        return repositories
    return [
        repo
        for repo in repositories
        if needle in str(repo.get("repo_name", "")).lower()
        or needle in str(repo.get("repo_path", "")).lower()
    ]


def _default_repo_index(repositories: list[dict[str, Any]]) -> int:
    selected_repo_name = st.session_state.selected_repo_name
    if not selected_repo_name:
        return 0
    for index, repo in enumerate(repositories):
        if repo.get("repo_name") == selected_repo_name:
            return index
    return 0


def _init_session_state() -> None:
    st.session_state.setdefault("repo_path_input", "")
    st.session_state.setdefault("repo_name_input", "")
    st.session_state.setdefault("persist_vectors", True)
    st.session_state.setdefault("query_input", "")
    st.session_state.setdefault("selected_repo_name", "")
    st.session_state.setdefault("selected_repo_path", "")
    st.session_state.setdefault("last_ingestion", None)
    st.session_state.setdefault("last_query_response", None)
    st.session_state.setdefault("last_query_error", "")
    st.session_state.setdefault("last_query_request_id", "")
    st.session_state.setdefault("repo_filter_text", "")


def _render_theme() -> None:
    st.markdown(
        """
        <style>
          .stApp {
            background:
              radial-gradient(circle at top left, rgba(230, 171, 106, 0.18), transparent 24%),
              radial-gradient(circle at top right, rgba(87, 132, 255, 0.16), transparent 22%),
              linear-gradient(180deg, #f7f3ec 0%, #f4f7fb 42%, #eef4fb 100%);
          }
          [data-testid="stSidebar"] {
            background:
              linear-gradient(180deg, rgba(20, 28, 45, 0.97) 0%, rgba(30, 39, 59, 0.98) 100%);
            border-right: 1px solid rgba(255, 255, 255, 0.08);
          }
          [data-testid="stSidebar"] * {
            color: #eef3ff;
          }
          [data-testid="stSidebar"] code {
            color: #d9ecff !important;
          }
          .page-header {
            margin: 0 0 1rem 0;
            padding: 0.4rem 0 0.6rem 0;
          }
          .page-kicker,
          .sidebar-kicker,
          .response-kicker,
          .mini-info-label,
          .runtime-label,
          .stat-label {
            font-size: 0.76rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #8e6b43;
          }
          .page-header h1 {
            margin: 0;
            font-size: 4rem;
            line-height: 0.95;
            color: #252b3d;
          }
          .page-header p {
            margin: 0.5rem 0 0 0;
            font-size: 1.08rem;
            color: #5a6577;
          }
          .stat-card,
          .runtime-card,
          .mini-info-card,
          .node-card,
          .repo-card {
            background: rgba(255, 255, 255, 0.74);
            border: 1px solid rgba(40, 48, 62, 0.08);
            border-radius: 22px;
            padding: 1rem 1.05rem;
            box-shadow: 0 18px 36px rgba(24, 33, 52, 0.07);
            backdrop-filter: blur(10px);
          }
          .stat-card {
            min-height: 126px;
          }
          .stat-value {
            font-size: 1.55rem;
            font-weight: 700;
            color: #222b3d;
            margin-top: 0.3rem;
            word-break: break-word;
          }
          .stat-detail,
          .repo-card-meta,
          .repo-card-path,
          .mini-info-detail,
          .runtime-detail,
          .node-time,
          .node-details {
            color: #647084;
            font-size: 0.92rem;
          }
          .sidebar-brand {
            margin-bottom: 1rem;
          }
          .sidebar-brand h3 {
            margin: 0.15rem 0 0 0;
            font-size: 1.6rem;
            color: #ffffff;
          }
          .runtime-card {
            background: rgba(255, 255, 255, 0.08);
            border-color: rgba(255, 255, 255, 0.08);
            box-shadow: none;
            margin-bottom: 0.75rem;
          }
          .runtime-value {
            margin-top: 0.28rem;
            font-size: 1rem;
            font-weight: 600;
            color: #ffffff;
            word-break: break-word;
          }
          .runtime-label {
            color: #9fb2d8;
          }
          .runtime-detail {
            color: #d3def6;
          }
          .repo-card {
            margin-bottom: 0.8rem;
          }
          .repo-card-compact {
            padding: 0.85rem 0.9rem;
            border-radius: 18px;
          }
          .repo-card-selected {
            border-color: rgba(51, 103, 255, 0.28);
            box-shadow: 0 18px 40px rgba(46, 89, 210, 0.11);
          }
          .repo-card-top,
          .node-card-top,
          .response-head {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.75rem;
          }
          .repo-card-name,
          .response-title,
          .node-name,
          .mini-info-value {
            font-size: 1rem;
            font-weight: 700;
            color: #222b3d;
            word-break: break-word;
          }
          .repo-chip,
          .response-chip {
            display: inline-flex;
            align-items: center;
            gap: 0.2rem;
            border-radius: 999px;
            background: rgba(35, 79, 187, 0.08);
            color: #264a8e;
            padding: 0.32rem 0.7rem;
            font-size: 0.78rem;
            font-weight: 700;
            white-space: nowrap;
          }
          .repo-card-path,
          .node-details {
            word-break: break-word;
          }
          .mini-signal {
            border-radius: 16px;
            background: rgba(255, 255, 255, 0.8);
            border: 1px solid rgba(33, 45, 63, 0.08);
            padding: 0.75rem 0.8rem;
            color: #334258;
            font-weight: 600;
            margin-bottom: 0.6rem;
          }
          .response-meta-group {
            display: flex;
            flex-wrap: wrap;
            justify-content: flex-end;
            gap: 0.5rem;
          }
          .node-duration {
            font-weight: 700;
            color: #2c4d87;
          }
          .button-spacer {
            height: 1.6rem;
          }
          div[data-testid="stMetric"] {
            background: rgba(255, 255, 255, 0.72);
            border: 1px solid rgba(30, 40, 55, 0.07);
            border-radius: 18px;
            padding: 0.8rem 0.9rem;
            box-shadow: 0 18px 36px rgba(24, 33, 52, 0.05);
          }
          div[data-testid="stDataFrame"] {
            border-radius: 18px;
            overflow: hidden;
          }
        </style>
        """,
        unsafe_allow_html=True,
    )
