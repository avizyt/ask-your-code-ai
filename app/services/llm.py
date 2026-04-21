from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

import httpx

from app.core.config import Settings
from app.core.exceptions import ExternalDependencyError

MessageRole = Literal["system", "user", "assistant"]


@dataclass(slots=True)
class ChatMessage:
    role: MessageRole
    content: str


@dataclass(slots=True)
class CompletionResult:
    text: str
    provider: str
    model: str
    usage: dict[str, int]


class ChatCompletionClient(Protocol):
    def complete(self, messages: list[ChatMessage]) -> CompletionResult:
        """Generate a response from a chat model."""


class OpenAICompatibleChatClient:
    def __init__(
        self,
        provider: str,
        model: str,
        base_url: str,
        api_key: str,
        timeout_seconds: float,
        temperature: float,
        max_tokens: int,
    ) -> None:
        self.provider = provider
        self.model = model
        self.base_url = self._normalize_base_url(base_url)
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._model_validated = False
        self.validate_model = True
        self.client = httpx.Client(
            timeout=httpx.Timeout(timeout_seconds, connect=min(timeout_seconds, 10.0))
        )

    def complete(self, messages: list[ChatMessage]) -> CompletionResult:
        self._ensure_model_available()
        try:
            response = self.client.post(
                f"{self.base_url}/chat/completions",
                headers=self._headers(),
                json={
                    "model": self.model,
                    "messages": [
                        {"role": message.role, "content": message.content}
                        for message in messages
                    ],
                    "temperature": self.temperature,
                    "max_tokens": self.max_tokens,
                },
            )
            response.raise_for_status()
        except httpx.TimeoutException as exc:
            raise ExternalDependencyError(
                "Timed out while waiting for the configured chat model.",
                details={
                    "provider": self.provider,
                    "model": self.model,
                    "base_url": self.base_url,
                    "reason": str(exc),
                },
            ) from exc
        except httpx.HTTPStatusError as exc:
            response_text = exc.response.text[:300] if exc.response is not None else ""
            raise ExternalDependencyError(
                "Chat request was rejected by the configured provider.",
                details={
                    "provider": self.provider,
                    "model": self.model,
                    "base_url": self.base_url,
                    "status_code": str(exc.response.status_code) if exc.response else "",
                    "reason": response_text or str(exc),
                },
            ) from exc
        except httpx.HTTPError as exc:
            raise ExternalDependencyError(
                "Failed to reach the configured model provider.",
                details={
                    "provider": self.provider,
                    "model": self.model,
                    "base_url": self.base_url,
                    "reason": str(exc),
                },
            ) from exc

        payload = response.json()
        choice = payload["choices"][0]["message"]["content"]
        text = self._coerce_text(choice)
        usage = payload.get("usage") or {}
        return CompletionResult(
            text=text,
            provider=self.provider,
            model=self.model,
            usage={
                "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                "completion_tokens": int(usage.get("completion_tokens", 0)),
                "total_tokens": int(usage.get("total_tokens", 0)),
            },
        )

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _coerce_text(self, content: str | list[dict[str, str]]) -> str:
        if isinstance(content, str):
            return content.strip()
        parts = [
            str(item.get("text", ""))
            for item in content
            if item.get("type") == "text"
        ]
        return "\n".join(part for part in parts if part).strip()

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

    def _ensure_model_available(self) -> None:
        if self._model_validated or not self.validate_model:
            return

        try:
            response = self.client.get(f"{self.base_url}/models", headers=self._headers())
            response.raise_for_status()
        except httpx.TimeoutException as exc:
            # Some OpenAI-compatible providers, including local LM Studio setups,
            # may answer chat requests reliably while the model catalog is slow or
            # temporarily unavailable. Fall back to the real completion request.
            self._model_validated = True
            return
        except httpx.HTTPStatusError:
            self._model_validated = True
            return
        except httpx.HTTPError as exc:
            self._model_validated = True
            return

        payload = response.json()
        models = [
            str(item.get("id", "")).strip()
            for item in payload.get("data", [])
            if str(item.get("id", "")).strip()
        ]
        if models and self.model not in models:
            raise ExternalDependencyError(
                "The configured chat model is not available from the provider.",
                details={
                    "provider": self.provider,
                    "model": self.model,
                    "available_models": ", ".join(models[:20]),
                },
            )
        self._model_validated = True


class AnthropicChatClient:
    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str,
        api_version: str,
        timeout_seconds: float,
        temperature: float,
        max_tokens: int,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.api_version = api_version
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.client = httpx.Client(timeout=timeout_seconds)

    def complete(self, messages: list[ChatMessage]) -> CompletionResult:
        system_prompt = "\n\n".join(
            message.content for message in messages if message.role == "system"
        ).strip()
        conversation = [
            {"role": message.role, "content": message.content}
            for message in messages
            if message.role != "system"
        ]

        payload: dict[str, object] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": conversation,
            "temperature": self.temperature,
        }
        if system_prompt:
            payload["system"] = system_prompt

        response = self.client.post(
            f"{self.base_url}/v1/messages",
            headers={
                "content-type": "application/json",
                "x-api-key": self.api_key,
                "anthropic-version": self.api_version,
            },
            json=payload,
        )
        response.raise_for_status()
        body = response.json()
        text_blocks = [
            str(block.get("text", ""))
            for block in body.get("content", [])
            if block.get("type") == "text"
        ]
        usage = body.get("usage") or {}
        input_tokens = int(usage.get("input_tokens", 0))
        output_tokens = int(usage.get("output_tokens", 0))
        return CompletionResult(
            text="\n".join(block for block in text_blocks if block).strip(),
            provider="anthropic",
            model=self.model,
            usage={
                "prompt_tokens": input_tokens,
                "completion_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens,
            },
        )


def build_chat_completion_client(settings: Settings) -> ChatCompletionClient:
    if settings.chat_provider == "anthropic":
        return AnthropicChatClient(
            model=settings.chat_model,
            base_url=settings.chat_base_url,
            api_key=settings.chat_api_key,
            api_version=settings.anthropic_api_version,
            timeout_seconds=settings.chat_timeout_seconds,
            temperature=settings.chat_temperature,
            max_tokens=settings.chat_max_tokens,
        )

    client = OpenAICompatibleChatClient(
        provider=settings.chat_provider,
        model=settings.chat_model,
        base_url=settings.chat_base_url,
        api_key=settings.chat_api_key,
        timeout_seconds=settings.chat_timeout_seconds,
        temperature=settings.chat_temperature,
        max_tokens=settings.chat_max_tokens,
    )
    client.validate_model = settings.validate_remote_models
    return client
