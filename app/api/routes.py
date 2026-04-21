from __future__ import annotations

from fastapi import APIRouter, Depends, Query, Request

from app.models.ingestion import HealthResponse, IngestionRequest, IngestionSummary
from app.models.observability import ExperimentsResponse, MetricsResponse
from app.services.ingestion import RepositoryIngestionService
from app.models.query import QueryRequest, QueryResponse
from app.services.observability import ObservabilityQueryService
from app.services.query import RepositoryQueryService

router = APIRouter()


def get_ingestion_service(request: Request) -> RepositoryIngestionService:
    return request.app.state.ingestion_service


def get_query_service(request: Request) -> RepositoryQueryService:
    return request.app.state.query_service


def get_observability_service(request: Request) -> ObservabilityQueryService:
    return request.app.state.observability_service


@router.get("/health", response_model=HealthResponse)
def healthcheck() -> HealthResponse:
    return HealthResponse(status="ok")


@router.post("/ingest-repo", response_model=IngestionSummary)
def ingest_repository(
    payload: IngestionRequest,
    ingestion_service: RepositoryIngestionService = Depends(get_ingestion_service),
) -> IngestionSummary:
    return ingestion_service.ingest(payload)


@router.post("/query", response_model=QueryResponse)
def query_repository(
    payload: QueryRequest,
    query_service: RepositoryQueryService = Depends(get_query_service),
) -> QueryResponse:
    return query_service.query(payload)


@router.get("/metrics", response_model=MetricsResponse)
def get_metrics(
    request_ids: list[str] | None = Query(default=None),
    observability_service: ObservabilityQueryService = Depends(get_observability_service),
) -> MetricsResponse:
    return observability_service.get_metrics(request_ids=request_ids)


@router.get("/experiments", response_model=ExperimentsResponse)
def get_experiments(
    observability_service: ObservabilityQueryService = Depends(get_observability_service),
) -> ExperimentsResponse:
    return observability_service.get_experiments()
