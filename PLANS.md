You are a senior AI engineer building a production-grade Agentic AI Codebase Assistant.

Goal:
Build a system that ingests a GitHub repository, indexes its code intelligently, and answers developer questions about architecture, functions, dependencies, and code flow using RAG + agentic orchestration.

Core requirements:
1. Use Python.
2. Backend must use FastAPI.
3. Use LangGraph for orchestration.
4. Use a vector database suitable for local development first.
5. Use code-aware chunking for Python via AST.
6. Support repository ingestion from a local folder first, then GitHub clone support.
7. Implement a query workflow with these stages:
   - planner
   - retriever
   - analyzer
   - dependency tracer
   - answer generator
   - evaluator
   - logger
8. Add observability:
   - latency
   - token usage
   - estimated cost
   - node-level execution logs
9. Add evaluation:
   - retrieval relevance
   - answer quality
   - groundedness / hallucination risk
10. Keep the architecture modular and production-oriented.
11. Avoid framework over-abstraction; prefer explicit code over hidden magic.
12. Start with Python repositories only.
13. Build the project in phases with clean commits and clear TODOs.

Deliverables:
- working code
- clean folder structure
- .env.example
- requirements or pyproject
- README with architecture and setup
- sample evaluation dataset
- API endpoints
- basic tests

Important:
Do not try to build everything at once.
Build phase by phase.
At the end of each phase, summarize:
- what was built
- what remains
- how to test it
- risks / assumptions

Build this project in the following order.

Phase 0 - Project setup
- Initialize repository structure
- Add pyproject.toml or requirements.txt
- Add .env.example
- Add basic README
- Add configuration module
- Add logging setup
- Add Makefile or task runner if helpful

Phase 1 - Core ingestion and indexing
- Implement local repository ingestion
- Scan Python files only
- Parse files safely
- Extract chunks at file, class, and function level using Python AST
- Store chunk metadata:
  - repo name
  - file path
  - symbol name
  - symbol type
  - start line / end line
  - imports if available
- Generate embeddings
- Index chunks in vector store

Phase 2 - Basic RAG query pipeline
- Implement semantic retrieval
- Build a simple answer generation flow from retrieved chunks
- Return:
  - answer
  - cited file paths
  - retrieved chunk metadata

Phase 3 - LangGraph orchestration
- Implement state schema
- Add nodes:
  - planner
  - retriever
  - analyzer
  - dependency_tracer
  - generator
  - evaluator
  - logger
- Wire graph with deterministic flow first
- Keep retry logic out until baseline works

Phase 4 - Dependency intelligence
- Add symbol lookup and cross-reference utilities
- Trace function/class usage where feasible
- Expose dependency context to the analyzer/generator

Phase 5 - Evaluation and observability
- Track latency, token usage, and estimated cost per request
- Log node execution events
- Add evaluation module for:
  - retrieval relevance
  - answer quality
  - groundedness
- Add a small benchmark dataset of codebase questions and expected evidence

Phase 6 - API and UX
- FastAPI endpoints:
  - POST /ingest-repo
  - POST /query
  - GET /health
  - GET /metrics
  - GET /experiments
- Return structured JSON
- Add simple CLI or minimal frontend only if core API is stable

Phase 7 - Hardening
- Add tests
- Improve error handling
- Document setup and architecture
- Add Dockerfile
- Add example run instructions

For each phase:
1. implement code
2. explain design decisions
3. show file tree changes
4. list exact commands to run
5. stop before starting the next phase


Tech stack constraints:

Language:
- Python 3.11+

Backend:
- FastAPI
- Uvicorn

Orchestration:
- LangGraph
- LangChain only where useful, avoid over-dependence

LLM:
- OpenAI API

Embeddings:
- OpenAI embeddings initially

Vector store:
- ChromaDB for local MVP

Code parsing:
- Python ast for Python repositories
- Design with future extension to tree-sitter, but do not implement tree-sitter in MVP

Storage:
- SQLite for metrics / evaluation logs
- local filesystem for repo cache

Config:
- python-dotenv or pydantic-settings

Observability:
- structured Python logging
- SQLite log tables for request-level metrics

Testing:
- pytest

Packaging:
- pyproject.toml preferred

Deployment:
- Docker after MVP

Create this initial folder structure:

codebase-assistant/
  app/
    api/
    core/
    services/
    graph/
    evaluation/
    storage/
    models/
    utils/
  scripts/
  tests/
  data/
    sample_repos/
    eval/
  docs/
  .env.example
  README.md
  pyproject.toml


Create a typed LangGraph state model with at least these fields:

- query: str
- repo_id: str
- plan: list[str]
- retrieved_chunks: list[dict]
- analyzed_context: str
- dependency_context: dict
- answer: str
- citations: list[dict]
- metrics: dict
- eval_results: dict
- logs: list[dict]
- errors: list[str]

Keep it extensible and serializable.


Implement these LangGraph nodes with clear input/output contracts:

1. planner_node
- input: query
- output: plan steps

2. retriever_node
- input: query, repo_id
- output: retrieved_chunks

3. analyzer_node
- input: query, retrieved_chunks
- output: analyzed_context

4. dependency_tracer_node
- input: retrieved_chunks
- output: dependency_context

5. generator_node
- input: query, analyzed_context, dependency_context
- output: answer, citations

6. evaluator_node
- input: query, retrieved_chunks, answer
- output: eval_results

7. logger_node
- input: full state
- output: request log entry

Use simple deterministic behavior first.


Acceptance criteria:

Ingestion is done when:
- a local Python repo can be scanned
- AST chunks are created
- chunk metadata is persisted
- embeddings are stored in ChromaDB

RAG is done when:
- a user can ask a question
- relevant chunks are retrieved
- an answer is generated with file citations

LangGraph is done when:
- the full graph executes end to end
- each node writes structured logs
- state transitions are visible and testable

Evaluation is done when:
- a benchmark dataset exists
- the system computes retrieval relevance
- the system records answer quality and groundedness heuristics

Observability is done when:
- latency is recorded
- token usage is recorded
- estimated cost is recorded
- per-node execution events are stored


Rules:
- Do not introduce unnecessary frameworks
- Do not build frontend before the backend is stable
- Do not skip tests for core parsing/retrieval logic
- Do not hide important logic inside giant helper files
- Prefer small modules with explicit responsibilities
- Keep functions testable
- Explain tradeoffs before major architecture choices