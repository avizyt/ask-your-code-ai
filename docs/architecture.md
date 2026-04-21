# Architecture Notes

This codebase currently implements the foundational layers for repository ingestion, indexing, retrieval, answer generation, and deterministic LangGraph orchestration.

## Module Boundaries

- `app.core`
  - application configuration and structured logging
- `app.api.error_handlers`
  - centralized mapping from app/service exceptions to HTTP responses
- `app.api`
  - FastAPI routes and request wiring
- `app.services.scanner`
  - repository traversal and Python file discovery
- `app.services.parser`
  - AST parsing and chunk generation
- `app.services.ingestion`
  - orchestration for scan -> parse -> persist -> vectorize
- `app.storage.manifest`
  - JSONL and summary persistence for chunk metadata
- `app.storage.vector_store`
  - vector store abstraction plus Chroma retrieval implementation
- `app.storage.embeddings`
  - deterministic and OpenAI-compatible embedding providers
- `app.storage.observability`
  - SQLite-backed persistence for request runs, node events, and benchmark results
- `app.services.llm`
  - chat model clients for local OpenAI-compatible endpoints, OpenAI, and Anthropic
- `app.services.query`
  - query service wrapper around the compiled graph
- `app.services.observability`
  - structured views over persisted metrics and benchmark data
- `app.services.symbols`
  - manifest-backed symbol lookup and dependency resolution utilities
- `app.graph.state`
  - typed shared LangGraph state schema
- `app.graph.nodes`
  - planner, retriever, analyzer, dependency tracer, generator, evaluator, and logger nodes
- `app.graph.workflow`
  - LangGraph builder and deterministic node sequencing
- `app.evaluation`
  - benchmark dataset loading and run orchestration

## Provider Strategy

The project now supports provider switching entirely through configuration:

- local chat and embedding models through OpenAI-compatible APIs such as LM Studio
- OpenAI chat and embeddings
- Anthropic chat generation

Embeddings remain OpenAI-compatible in this phase because that maps directly to both LM Studio and OpenAI. Anthropic support is focused on answer generation.

## Graph Workflow

The Phase 3 query path is now orchestrated by LangGraph with a linear deterministic flow:

1. `planner_node`
2. `retriever_node`
3. `analyzer_node`
4. `dependency_tracer_node`
5. `generator_node`
6. `evaluator_node`
7. `logger_node`

The shared graph state carries:

- `query`
- `repo_id`
- `plan`
- `retrieved_chunks`
- `analyzed_context`
- `dependency_context`
- `answer`
- `citations`
- `metrics`
- `eval_results`
- `logs`
- `errors`

This keeps state transitions visible and testable while preserving the provider-switching work from Phase 2.

## Dependency Intelligence

Phase 4 extends the AST metadata captured during ingestion with `referenced_symbols`.
That metadata is persisted to manifests and vector metadata, then used by a manifest-backed
symbol lookup service to resolve local references back to indexed definitions.

The current dependency tracing supports:

- exact qualified-name matches
- direct symbol-name matches
- suffix matches such as `Class.method` resolving from `method`

The dependency tracer now returns:

- referenced symbols seen in retrieved chunks
- resolved symbol definitions
- related files
- related symbol names
- unresolved symbols that could not be mapped back to indexed definitions

## Data Written During Ingestion

- `data/manifests/<repo_name>/chunks.jsonl`
  - one JSON document per chunk
- `data/manifests/<repo_name>/summary.json`
  - aggregate counts and parse errors
- `data/chroma/`
  - ChromaDB persistent storage when enabled

## Observability Persistence

Phase 5 persists runtime observability to SQLite so request-level metrics survive beyond
the in-memory response payload. The store records:

- one row per query run
- one row per node execution event
- one row per benchmark run
- one row per benchmark case result

Tracked request metrics include:

- latency in milliseconds
- prompt, completion, and total token counts
- estimated chat cost
- retrieval relevance
- groundedness
- answer quality

## API Surface

Phase 6 adds structured observability endpoints:

- `GET /metrics`
  - aggregate request metrics
  - recent query runs
  - node-event details for selected request ids
- `GET /experiments`
  - benchmark run history
  - recent benchmark case results

## Hardening

Phase 7 adds:

- typed domain/application exceptions
- structured JSON API error responses
- graceful handling of external model-provider failures
- non-blocking observability persistence during query responses
- container packaging through Docker
