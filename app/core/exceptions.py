from __future__ import annotations


class AppError(Exception):
    def __init__(
        self,
        message: str,
        *,
        error_code: str,
        details: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.error_code = error_code
        self.details = details or {}


class ResourceNotFoundError(AppError):
    def __init__(self, message: str, *, details: dict[str, str] | None = None) -> None:
        super().__init__(message, error_code="resource_not_found", details=details)


class InvalidRepositoryError(AppError):
    def __init__(self, message: str, *, details: dict[str, str] | None = None) -> None:
        super().__init__(message, error_code="invalid_repository", details=details)


class ExternalDependencyError(AppError):
    def __init__(self, message: str, *, details: dict[str, str] | None = None) -> None:
        super().__init__(message, error_code="external_dependency_error", details=details)


class QueryExecutionError(AppError):
    def __init__(self, message: str, *, details: dict[str, str] | None = None) -> None:
        super().__init__(message, error_code="query_execution_error", details=details)
