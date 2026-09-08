from __future__ import annotations

from abc import ABC, abstractmethod
from typing import AsyncIterator

from models import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    CompletionRequest,
    CompletionResponse,
    EmbeddingRequest,
    EmbeddingResponse,
    ModelListResponse,
)


class BackendBase(ABC):
    """Abstract base for all LLM backends."""

    @abstractmethod
    async def chat(self, request: ChatCompletionRequest, bare_model: str) -> ChatCompletionResponse:
        ...

    @abstractmethod
    async def chat_stream(
        self, request: ChatCompletionRequest, bare_model: str
    ) -> AsyncIterator[str]:
        """Yield SSE lines (e.g. 'data: {...}\\n\\n')."""
        ...

    async def complete(self, request: CompletionRequest, bare_model: str) -> CompletionResponse:
        raise NotImplementedError("Legacy completions not supported by this backend")

    async def embed(self, request: EmbeddingRequest, bare_model: str) -> EmbeddingResponse:
        raise NotImplementedError("Embeddings not supported by this backend")

    async def list_models(self) -> ModelListResponse:
        return ModelListResponse(data=[])
