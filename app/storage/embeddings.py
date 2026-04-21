from __future__ import annotations

import math
from typing import Protocol

import httpx

from app.core.exceptions import ExternalDependencyError


class EmbeddingProvider(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Return a vector embedding for each input string."""

    def embed_query(self, text: str) -> list[float]:
        """Return a vector embedding for a single query string."""


class DeterministicEmbeddingProvider:
    """Offline-friendly placeholder embedder used until a remote model is wired in."""

    def __init__(self, dimensions: int = 64) -> None:
        self.dimensions = dimensions

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_text(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_text(text)

    def _embed_text(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        payload = text.encode("utf-8", errors="ignore") or b"\x00"
        for index, byte_value in enumerate(payload):
            bucket = index % self.dimensions
            vector[bucket] += byte_value / 255.0

        magnitude = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / magnitude for value in vector]


class OpenAICompatibleEmbeddingProvider:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout_seconds: float = 60.0,
        batch_size: int = 16,
        validate_model: bool = True,
    ) -> None:
        self.base_url = self._normalize_base_url(base_url)
        self.api_key = api_key
        self.model = model
        self.batch_size = max(1, batch_size)
        self.validate_model = validate_model
        self._model_validated = False
        self.client = httpx.Client(
            timeout=httpx.Timeout(timeout_seconds, connect=min(timeout_seconds, 10.0))
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        self._ensure_model_available()
        embeddings: list[list[float]] = []
        for batch in self._iter_batches(texts):
            embeddings.extend(self._embed_batch_with_retry(batch))
        return embeddings

    def embed_query(self, text: str) -> list[float]:
        vectors = self.embed_documents([text])
        return vectors[0]

    def _embed_batch_with_retry(self, texts: list[str]) -> list[list[float]]:
        try:
            return self._embed_batch(texts)
        except httpx.TimeoutException as exc:
            if len(texts) == 1:
                raise ExternalDependencyError(
                    "Embedding request timed out while indexing the repository.",
                    details={
                        "provider": "openai-compatible",
                        "model": self.model,
                        "base_url": self.base_url,
                        "batch_size": "1",
                        "reason": str(exc),
                    },
                ) from exc

            midpoint = max(1, len(texts) // 2)
            return self._embed_batch_with_retry(texts[:midpoint]) + self._embed_batch_with_retry(
                texts[midpoint:]
            )
        except httpx.HTTPStatusError as exc:
            response_text = exc.response.text[:300] if exc.response is not None else ""
            raise ExternalDependencyError(
                "Embedding request was rejected by the configured provider.",
                details={
                    "provider": "openai-compatible",
                    "model": self.model,
                    "base_url": self.base_url,
                    "status_code": str(exc.response.status_code) if exc.response else "",
                    "reason": response_text or str(exc),
                },
            ) from exc
        except httpx.HTTPError as exc:
            raise ExternalDependencyError(
                "Failed to reach the configured embedding provider.",
                details={
                    "provider": "openai-compatible",
                    "model": self.model,
                    "base_url": self.base_url,
                    "reason": str(exc),
                },
            ) from exc

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        payload = {
            "input": texts,
            "model": self.model,
            "encoding_format": "float",
        }
        response = self.client.post(
            f"{self.base_url}/embeddings",
            headers=self._headers(),
            json=payload,
        )
        response.raise_for_status()
        data = response.json().get("data", [])
        sorted_rows = sorted(data, key=lambda item: item["index"])
        return [row["embedding"] for row in sorted_rows]

    def _ensure_model_available(self) -> None:
        if self._model_validated or not self.validate_model:
            return

        try:
            response = self.client.get(f"{self.base_url}/models", headers=self._headers())
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            response_text = exc.response.text[:300] if exc.response is not None else ""
            raise ExternalDependencyError(
                "The embedding provider model catalog could not be validated.",
                details={
                    "provider": "openai-compatible",
                    "model": self.model,
                    "base_url": self.base_url,
                    "status_code": str(exc.response.status_code) if exc.response else "",
                    "reason": response_text or str(exc),
                },
            ) from exc
        except httpx.HTTPError as exc:
            raise ExternalDependencyError(
                "Failed to reach the configured embedding provider.",
                details={
                    "provider": "openai-compatible",
                    "model": self.model,
                    "base_url": self.base_url,
                    "reason": str(exc),
                },
            ) from exc

        payload = response.json()
        models = [
            str(item.get("id", "")).strip()
            for item in payload.get("data", [])
            if str(item.get("id", "")).strip()
        ]
        if models and self.model not in models:
            raise ExternalDependencyError(
                "The configured embedding model is not available from the provider.",
                details={
                    "provider": "openai-compatible",
                    "model": self.model,
                    "available_models": ", ".join(models[:20]),
                },
            )
        self._model_validated = True

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _normalize_base_url(self, base_url: str) -> str:
        normalized = base_url.rstrip("/")
        for suffix in (
            "/chat/completions",
            "/responses",
            "/completions",
            "/embeddings",
            "/models",
            "/chat",
        ):
            if normalized.endswith(suffix):
                return normalized[: -len(suffix)]
        return normalized

    def _iter_batches(self, texts: list[str]) -> list[list[str]]:
        return [
            texts[index : index + self.batch_size]
            for index in range(0, len(texts), self.batch_size)
        ]
