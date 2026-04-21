# Codebase Assistant

Production-grade agentic AI codebase assistant for Python repositories, built with FastAPI, LangGraph, ChromaDB, Streamlit, and provider-switchable LLM and embedding backends.

This project ingests a local Python repository, parses it with the Python AST, indexes structured code chunks, and answers repository questions with citations, dependency-aware retrieval, runtime observability, and benchmark evaluation.

## Why This Project Is Strong

This is not a thin chat wrapper around a vector database. It is an opinionated retrieval-and-analysis system with real engineering boundaries:

- deterministic ingestion pipeline for scanning, parsing, chunking, and indexing
- modular retrieval stack with reranking, dependency-aware expansion, and citation filtering
- provider switching by configuration only for LM Studio, OpenAI, and Anthropic
- LangGraph-based query orchestration with explicit node-level state
- persisted observability for latency, token usage, cost, benchmark runs, and node events
- Streamlit operator console plus FastAPI and CLI interfaces

the signal here is not only that the app works, but that it was built with production-minded concerns: modularity, traceability, failure handling, testability, and deployment ergonomics.

## What It Does

- indexes local Python repositories from CLI, API, or Streamlit UI
- parses files with the Python AST and creates chunks for files, classes, functions, and async functions
- stores chunk metadata in manifests and vector embeddings in ChromaDB
- answers repository questions with cited code evidence
- expands retrieval context with symbol-aware dependency tracing
- tracks latency, tokens, estimated cost, groundedness, answer quality, and benchmark outcomes
- supports local models through LM Studio’s OpenAI-compatible API as well as OpenAI and Anthropic

## System Architecture

```mermaid
flowchart LR
    A["Local Python Repository"] --> B["RepositoryScanner"]
    B --> C["PythonAstChunker"]
    C --> D["Code Chunks + Metadata"]
    D --> E["JsonManifestStore"]
    D --> F["Embedding Provider"]
    F --> G["ChromaVectorStore"]

    H["User Query"] --> I["LangGraph Query Workflow"]
    G --> I
    E --> J["RepositorySymbolLookup"]
    J --> I
    I --> K["Planner"]
    I --> L["Retriever + Reranker"]
    I --> M["Dependency Tracer"]
    I --> N["Generator"]
    I --> O["Evaluator"]
    I --> P["Logger"]

    N --> Q["FastAPI / CLI / Streamlit Response"]
    O --> R["SQLite Observability Store"]
    P --> R
```

### Query Flow

```mermaid
sequenceDiagram
    participant U as User
    participant API as API or UI
    participant G as LangGraph
    participant VS as Chroma Vector Store
    participant MS as Manifest + Symbols
    participant LLM as Chat Model
    participant OBS as SQLite Observability

    U->>API: Ask repository question
    API->>G: Build graph state
    G->>VS: Semantic retrieval
    VS-->>G: Candidate chunks
    G->>MS: Resolve related symbols
    MS-->>G: Dependency context
    G->>LLM: Generate grounded answer
    LLM-->>G: Answer + usage
    G->>OBS: Persist metrics and node logs
    G-->>API: Answer + citations + diagnostics
    API-->>U: Final response
```

## Core Modules

| Module | Responsibility |
| --- | --- |
| `app/core` | configuration, logging, and application exceptions |
| `app/services/scanner.py` | repository traversal and Python file discovery |
| `app/services/parser.py` | AST parsing and chunk generation |
| `app/services/ingestion.py` | scan -> parse -> persist -> vectorize orchestration |
| `app/storage/manifest.py` | JSONL chunk manifests and repo summaries |
| `app/storage/embeddings.py` | embedding providers for deterministic and OpenAI-compatible backends |
| `app/storage/vector_store.py` | ChromaDB integration and vector retrieval |
| `app/services/symbols.py` | symbol resolution and dependency lookup |
| `app/graph/*` | LangGraph state, nodes, and query workflow |
| `app/services/query.py` | graph-backed query service |
| `app/storage/observability.py` | SQLite request, node, and benchmark persistence |
| `app/ui/dashboard.py` | Streamlit operator console |

## Quality Signals

### Automated Verification

- current test suite status: `38 passed`
- typed domain errors and structured API error responses
- regression coverage for path resolution, vector store safety, retrieval quality, provider handling, and UI helpers

### Runtime and Benchmark Metrics

The system tracks more than just “did the model answer?” It measures:

| Category | Metrics |
| --- | --- |
| Retrieval | retrieved chunk count, citation precision, evidence recall |
| Generation | groundedness, answer quality, answer match score |
| Performance | end-to-end latency, node duration, token usage |
| Cost | prompt tokens, completion tokens, estimated cost |
| Benchmarking | pass rate, failure reasons, action items, tag summaries |

### Observability

Persisted to SQLite:

- query runs
- node execution events
- benchmark runs
- benchmark case results

This makes the system inspectable after the response is returned, which is critical for debugging retrieval quality and model behavior.

## Why It Is Good

### Strengths

- **Deterministic architecture:** LangGraph nodes make the query path explicit and easier to reason about than monolithic orchestration.
- **Config-driven provider strategy:** model switching happens through environment configuration, not code changes.
- **Production-minded observability:** request metrics and benchmark outcomes survive beyond a single process.
- **Grounded answer design:** retrieval, citation filtering, and dependency expansion are all aimed at reducing hallucinated repository answers.
- **Modular boundaries:** scanner, parser, retrieval, query orchestration, storage, and UI are cleanly separated.
- **Practical local-first workflow:** LM Studio support makes it inexpensive to run and easy to demonstrate offline.

### Trade-Offs

- **Python-only ingestion today:** this is deliberate and keeps parsing quality high, but multi-language support is still future work.
- **Deterministic graph shape:** easier to debug, but less adaptive than a planner/executor graph with dynamic branching.
- **Dependency tracing is useful but not complete:** alias imports, object method chains, and more advanced cross-file inference can still improve.
- **Evaluation is benchmark-driven, not human-ranked:** excellent for regression detection, but not a full substitute for domain review.

## Pros And Cons

| Pros | Cons |
| --- | --- |
| Clear architecture that is easy to explain | Currently specialized for Python repositories |
| Supports local and hosted providers with one config surface | Deep semantic code reasoning can still be improved |
| Strong observability and benchmarking story | Retrieval quality still depends on chunking and embedding quality |
| Good deployment shape: API, CLI, UI, Docker | No authentication or multi-tenant isolation yet |
| Practical for demos because it works with LM Studio | Not yet optimized for very large monorepos or distributed indexing |

## Tech Stack

- Python 3.12+
- FastAPI
- LangGraph
- ChromaDB
- Streamlit
- Pydantic Settings
- HTTPX
- Pytest
- LM Studio / OpenAI / Anthropic

## Repository Layout

```text
code-base-ai/
├── app/
│   ├── api/
│   ├── cli/
│   ├── core/
│   ├── evaluation/
│   ├── graph/
│   ├── models/
│   ├── services/
│   ├── storage/
│   └── ui/
├── data/
│   ├── eval/
│   └── sample_repos/
├── docs/
├── tests/
├── Dockerfile
├── compose.yaml
├── pyproject.toml
└── streamlit_app.py
```

## Quick Start

### Local Development

#### Windows PowerShell

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
Copy-Item .env.example .env
```

#### macOS / Linux

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
cp .env.example .env
```

### Start The API

```powershell
uvicorn app.main:app --reload
```

### Start The Streamlit UI

```powershell
streamlit run .\streamlit_app.py
```

### Run Tests

```powershell
python -m pytest
```

## Provider Configuration

The system is designed so that changing providers means editing configuration only.

### LM Studio

```env
CHAT_PROVIDER=local
CHAT_MODEL=gemma-4-e4b-it
CHAT_BASE_URL=http://127.0.0.1:1234/v1
CHAT_API_KEY=lm-studio

EMBEDDING_PROVIDER=local
EMBEDDING_MODEL=text-embedding-embeddinggemma-300m-qat
EMBEDDING_BASE_URL=http://127.0.0.1:1234/v1
EMBEDDING_API_KEY=lm-studio
EMBEDDING_TIMEOUT_SECONDS=180
EMBEDDING_BATCH_SIZE=16
```

### OpenAI

```env
CHAT_PROVIDER=openai
CHAT_MODEL=gpt-4.1-mini
CHAT_BASE_URL=https://api.openai.com/v1
CHAT_API_KEY=your-openai-key

EMBEDDING_PROVIDER=openai
EMBEDDING_MODEL=text-embedding-3-small
EMBEDDING_BASE_URL=https://api.openai.com/v1
EMBEDDING_API_KEY=your-openai-key
```

### Anthropic For Generation + OpenAI-Compatible Embeddings

```env
CHAT_PROVIDER=anthropic
CHAT_MODEL=claude-sonnet-4-20250514
CHAT_BASE_URL=https://api.anthropic.com
CHAT_API_KEY=your-anthropic-key
ANTHROPIC_API_VERSION=2023-06-01

EMBEDDING_PROVIDER=local
EMBEDDING_MODEL=text-embedding-embeddinggemma-300m-qat
EMBEDDING_BASE_URL=http://127.0.0.1:1234/v1
EMBEDDING_API_KEY=lm-studio
```

## Usage

### Ingest A Repository

```powershell
python -m app.cli.ingest --repo-path C:\Users\Avijit\Documents\Devs\quant-llm
```

### Query By Repository Name

```powershell
python -m app.cli.query --repo-name quant-llm --query "Where is the FastAPI app initialized?"
```

### Query By Path

```powershell
python -m app.cli.query --repo-path C:\Users\Avijit\Documents\Devs\quant-llm --query "Where is the FastAPI app initialized?"
```

### API Examples

```bash
curl -X POST http://127.0.0.1:8000/ingest-repo \
  -H "Content-Type: application/json" \
  -d '{"local_path":"C:\\Users\\Avijit\\Documents\\Devs\\quant-llm"}'
```

```bash
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"local_path":"C:\\Users\\Avijit\\Documents\\Devs\\quant-llm","query":"Where is the FastAPI app initialized?"}'
```

### Observability APIs

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/metrics
curl http://127.0.0.1:8000/experiments
```

## Docker Deployment

This repository now supports two deployment modes:

1. **API-only container**
2. **End-to-end stack with API + Streamlit UI via Docker Compose**

### API-Only

```bash
docker build -t codebase-assistant .
docker run --rm -p 8000:8000 --env-file .env codebase-assistant
```

### End-To-End With Docker Compose

The compose stack starts:

- `api` on `http://localhost:8000`
- `ui` on `http://localhost:8501`

It also mounts a host directory into the containers so repositories on your machine can be ingested from inside Docker.

#### Windows PowerShell

```powershell
$env:HOST_REPOS_DIR="C:/Users/Avijit/Documents/Devs"
docker compose up --build
```

Then ingest repositories from the mounted path inside the container:

```text
/workspace/host/quant-llm
```

#### macOS / Linux

```bash
export HOST_REPOS_DIR="$HOME/code"
docker compose up --build
```

### Compose Services

| Service | Port | Purpose |
| --- | --- | --- |
| `api` | `8000` | FastAPI query, ingestion, metrics, and experiment endpoints |
| `ui` | `8501` | Streamlit operator console |

### Compose Storage

Named volumes persist:

- Chroma index data
- manifest data
- observability database

This means re-indexed repositories and benchmark history survive container restarts.

## Benchmarking

Run the evaluation suite:

```powershell
python -m app.cli.evaluate --dataset-path .\data\eval\benchmark.jsonl
```

Fail the process on regressions:

```powershell
python -m app.cli.evaluate --dataset-path .\data\eval\benchmark.jsonl --fail-on-failures
```

This benchmark is designed to produce actionable outputs, not vanity metrics. It highlights:

- missing expected files or symbols
- noisy or forbidden citations
- groundedness failures
- answer specificity gaps
- latency and token costs
- next action items for improving retrieval quality

## Future Improvements

- multi-language parsing beyond Python
- stronger alias and object-method dependency resolution
- reranker improvements for hard cross-file reasoning cases
- richer benchmark datasets across larger real-world repositories
- authentication, user management, and multi-tenant deployment
- background ingestion jobs and incremental indexing
- CI/CD workflows with benchmark gates and release automation
- optional hybrid retrieval with lexical + semantic search

## Summary

- it has a clean end-user interface
- it has a traceable backend architecture
- it has measurable runtime quality
- it has benchmark-driven improvement loops
- it has containerized deployment
- it is designed to evolve without rewriting core layers


## Additional Documentation

- [Architecture Notes](docs/architecture.md)
