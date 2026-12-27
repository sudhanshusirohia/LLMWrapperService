from __future__ import annotations

import time
import uuid
from typing import AsyncIterator

from google import genai
from google.genai import types as genai_types

from backends.base import BackendBase
from config import settings
from models import (
    ChatChoice,
    ChatCompletionChunk,
    ChatCompletionChunkChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    DeltaMessage,
    ModelListResponse,
    ModelObject,
    UsageInfo,
)

KNOWN_MODELS = [
    "gemini-4-carbon",
    "gemini-4-helium",
    "gemini-4-hydrogen",
    "gemini-4-neon",
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
]


def _extract_content(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.text or "" for p in content if hasattr(p, "text"))
    return ""


def _build_contents(messages) -> tuple[list, str | None]:
    """Convert OpenAI messages → (genai contents list, system_instruction)."""
    system_parts: list[str] = []
    contents: list[genai_types.Content] = []

    for msg in messages:
        text = _extract_content(msg.content)
        if msg.role == "system":
            system_parts.append(text)
        elif msg.role == "user":
            contents.append(
                genai_types.Content(role="user", parts=[genai_types.Part(text=text)])
            )
        elif msg.role == "assistant":
            contents.append(
                genai_types.Content(role="model", parts=[genai_types.Part(text=text)])
            )

    system = "\n\n".join(system_parts) or None
    return contents, system


class GeminiBackend(BackendBase):

    def __init__(self) -> None:
        self._client = genai.Client(api_key=settings.google_api_key)

    async def chat(self, request: ChatCompletionRequest, bare_model: str) -> ChatCompletionResponse:
        contents, system = _build_contents(request.messages)

        config = genai_types.GenerateContentConfig(
            system_instruction=system,
            max_output_tokens=request.max_tokens,
            temperature=request.temperature,
        )

        response = await self._client.aio.models.generate_content(
            model=bare_model or settings.gemini_model,
            contents=contents,
            config=config,
        )

        result_text = response.text or ""

        usage = UsageInfo()
        if hasattr(response, "usage_metadata") and response.usage_metadata:
            u = response.usage_metadata
            inp = getattr(u, "prompt_token_count", 0) or 0
            out = getattr(u, "candidates_token_count", 0) or 0
            usage = UsageInfo(prompt_tokens=inp, completion_tokens=out, total_tokens=inp + out)

        return ChatCompletionResponse(
            id=f"chatcmpl-{uuid.uuid4().hex}",
            model=request.model,
            choices=[ChatChoice(
                message=ChatMessage(role="assistant", content=result_text),
                finish_reason="stop",
            )],
            usage=usage,
        )

    async def chat_stream(
        self, request: ChatCompletionRequest, bare_model: str
    ) -> AsyncIterator[str]:
        contents, system = _build_contents(request.messages)

        config = genai_types.GenerateContentConfig(
            system_instruction=system,
            max_output_tokens=request.max_tokens,
            temperature=request.temperature,
        )

        chunk_id = f"chatcmpl-{uuid.uuid4().hex}"
        created = int(time.time())

        def _sse(delta: DeltaMessage, finish_reason=None, usage=None) -> str:
            chunk = ChatCompletionChunk(
                id=chunk_id,
                created=created,
                model=request.model,
                choices=[ChatCompletionChunkChoice(
                    index=0, delta=delta, finish_reason=finish_reason,
                )],
                usage=usage,
            )
            return f"data: {chunk.model_dump_json(exclude_none=True)}\n\n"

        # The opening chunk waits for Gemini to answer, so a rejected request
        # fails before the response starts.
        started = False

        async for chunk in await self._client.aio.models.generate_content_stream(
            model=bare_model or settings.gemini_model,
            contents=contents,
            config=config,
        ):
            if not started:
                started = True
                yield _sse(DeltaMessage(role="assistant"))
            text = chunk.text
            if text:
                yield _sse(DeltaMessage(content=text))

        if not started:
            yield _sse(DeltaMessage(role="assistant"))
        yield _sse(DeltaMessage(), finish_reason="stop")
        yield "data: [DONE]\n\n"

    async def list_models(self) -> ModelListResponse:
        return ModelListResponse(data=[
            ModelObject(id=f"gemini/{m}", owned_by="google")
            for m in KNOWN_MODELS
        ])
