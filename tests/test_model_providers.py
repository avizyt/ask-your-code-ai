from __future__ import annotations

import httpx
import pytest

from app.core.exceptions import ExternalDependencyError
from app.services.llm import ChatMessage, OpenAICompatibleChatClient
from app.storage.embeddings import OpenAICompatibleEmbeddingProvider


class RecordingEmbeddingClient:
    def __init__(
        self,
        *,
        models: list[dict[str, str]] | None = None,
        timeout_batch_sizes: set[int] | None = None,
    ) -> None:
        self.models = models or [{"id": "embed-model"}]
        self.timeout_batch_sizes = set(timeout_batch_sizes or set())
        self.post_batch_sizes: list[int] = []

    def get(self, url: str, headers: dict[str, str]) -> httpx.Response:
        request = httpx.Request("GET", url, headers=headers)
        return httpx.Response(200, request=request, json={"data": self.models})

    def post(
        self,
        url: str,
        headers: dict[str, str],
        json: dict[str, object],
    ) -> httpx.Response:
        request = httpx.Request("POST", url, headers=headers)
        inputs = list(json["input"])
        batch_size = len(inputs)
        self.post_batch_sizes.append(batch_size)
        if batch_size in self.timeout_batch_sizes:
            self.timeout_batch_sizes.remove(batch_size)
            raise httpx.ReadTimeout("embedding timeout", request=request)

        return httpx.Response(
            200,
            request=request,
            json={
                "data": [
                    {"index": index, "embedding": [float(index + 1)]}
                    for index, _ in enumerate(inputs)
                ]
            },
        )


class TimeoutThenChatClient:
    def __init__(self) -> None:
        self.model_checks = 0
        self.chat_posts = 0

    def get(self, url: str, headers: dict[str, str]) -> httpx.Response:
        self.model_checks += 1
        request = httpx.Request("GET", url, headers=headers)
        raise httpx.ReadTimeout("models timeout", request=request)

    def post(
        self,
        url: str,
        headers: dict[str, str],
        json: dict[str, object],
    ) -> httpx.Response:
        self.chat_posts += 1
        request = httpx.Request("POST", url, headers=headers)
        return httpx.Response(
            200,
            request=request,
            json={
                "choices": [{"message": {"content": "ok"}}],
                "usage": {
                    "prompt_tokens": 3,
                    "completion_tokens": 2,
                    "total_tokens": 5,
                },
            },
        )


def test_chat_client_normalizes_lmstudio_responses_base_url() -> None:
    client = OpenAICompatibleChatClient(
        provider="local",
        model="chat-model",
        base_url="http://127.0.0.1:1234/v1/responses",
        api_key="lm-studio",
        timeout_seconds=10,
        temperature=0.1,
        max_tokens=128,
    )

    assert client.base_url == "http://127.0.0.1:1234/v1"


def test_chat_client_falls_back_when_model_catalog_times_out() -> None:
    client = OpenAICompatibleChatClient(
        provider="local",
        model="chat-model",
        base_url="http://127.0.0.1:1234/v1",
        api_key="lm-studio",
        timeout_seconds=10,
        temperature=0.1,
        max_tokens=128,
    )
    fake_client = TimeoutThenChatClient()
    client.client = fake_client  # type: ignore[assignment]

    result = client.complete([ChatMessage(role="user", content="hello")])

    assert result.text == "ok"
    assert fake_client.model_checks == 1
    assert fake_client.chat_posts == 1


def test_embedding_provider_normalizes_lmstudio_embeddings_base_url() -> None:
    provider = OpenAICompatibleEmbeddingProvider(
        base_url="http://127.0.0.1:1234/v1/embeddings",
        api_key="lm-studio",
        model="embed-model",
        validate_model=False,
    )

    assert provider.base_url == "http://127.0.0.1:1234/v1"


def test_embedding_provider_batches_large_requests() -> None:
    provider = OpenAICompatibleEmbeddingProvider(
        base_url="http://127.0.0.1:1234/v1",
        api_key="lm-studio",
        model="embed-model",
        batch_size=2,
    )
    fake_client = RecordingEmbeddingClient()
    provider.client = fake_client  # type: ignore[assignment]

    vectors = provider.embed_documents(["alpha", "beta", "gamma"])

    assert len(vectors) == 3
    assert fake_client.post_batch_sizes == [2, 1]


def test_embedding_provider_splits_batches_when_timeout_occurs() -> None:
    provider = OpenAICompatibleEmbeddingProvider(
        base_url="http://127.0.0.1:1234/v1",
        api_key="lm-studio",
        model="embed-model",
        batch_size=4,
    )
    fake_client = RecordingEmbeddingClient(timeout_batch_sizes={4})
    provider.client = fake_client  # type: ignore[assignment]

    vectors = provider.embed_documents(["a", "b", "c", "d"])

    assert len(vectors) == 4
    assert fake_client.post_batch_sizes == [4, 2, 2]


def test_embedding_provider_raises_if_configured_model_is_missing() -> None:
    provider = OpenAICompatibleEmbeddingProvider(
        base_url="http://127.0.0.1:1234/v1",
        api_key="lm-studio",
        model="missing-model",
    )
    provider.client = RecordingEmbeddingClient(models=[{"id": "embed-model"}])  # type: ignore[assignment]

    with pytest.raises(ExternalDependencyError) as exc_info:
        provider.embed_documents(["hello"])

    assert exc_info.value.error_code == "external_dependency_error"
    assert "not available" in exc_info.value.message.lower()
