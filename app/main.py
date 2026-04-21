from __future__ import annotations

from fastapi import FastAPI

from app.api.error_handlers import register_exception_handlers
from app.api.routes import router as api_router
from app.core.config import Settings, get_settings
from app.core.logging import configure_logging
from app.services.ingestion import RepositoryIngestionService, build_ingestion_service
from app.services.observability import ObservabilityQueryService
from app.services.query import RepositoryQueryService, build_query_service_with_store
from app.storage.observability import SQLiteObservabilityStore


def create_app(
    settings: Settings | None = None,
    ingestion_service: RepositoryIngestionService | None = None,
    query_service: RepositoryQueryService | None = None,
    observability_store: SQLiteObservabilityStore | None = None,
    observability_service: ObservabilityQueryService | None = None,
) -> FastAPI:
    resolved_settings = settings or get_settings()
    configure_logging(resolved_settings.log_level)

    app = FastAPI(
        title=resolved_settings.app_name,
        version="0.1.0",
        description="Production-grade agentic AI codebase assistant for Python repositories.",
    )
    resolved_observability_store = observability_store or SQLiteObservabilityStore(
        resolved_settings.observability_db_path
    )
    app.state.settings = resolved_settings
    app.state.ingestion_service = ingestion_service or build_ingestion_service(
        resolved_settings
    )
    app.state.observability_store = resolved_observability_store
    app.state.query_service = query_service or build_query_service_with_store(
        settings=resolved_settings,
        observability_store=resolved_observability_store,
    )
    app.state.observability_service = (
        observability_service or ObservabilityQueryService(resolved_observability_store)
    )
    register_exception_handlers(app)
    app.include_router(api_router, prefix=resolved_settings.api_prefix)
    return app


app = create_app()


def run() -> None:
    import uvicorn

    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=True)
