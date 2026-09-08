from __future__ import annotations

import json
import uuid
import time
from typing import AsyncIterator

import httpx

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
    EmbeddingObject,
    EmbeddingRequest,
    EmbeddingResponse,
    ModelListResponse,
    ModelObject,
    UsageInfo,
)


class OllamaBackend(BackendBase):
    @property
    def base_url(self) -> str:
        return settings.ollama_base_url.rstrip("/")

    def _build_chat_payload(self, request: ChatCompletionRequest, bare_model: str) -> dict:
        messages = [
            {"role": m.role, "content": m.content if isinstance(m.content, str) else
             "".join(p.text or "" for p in m.content) if m.content else ""}
            for m in request.messages
        ]
        payload: dict = {"model": bare_model, "messages": messages, "stream": False}
        options: dict = {}
        if request.temperature is not None:
            options["temperature"] = request.temperature
        if request.top_p is not None:
            options["top_p"] = request.top_p
        if request.max_tokens is not None:
            options["num_predict"] = request.max_tokens
        if options:
            payload["options"] = options
        return payload

    async def chat(self, request: ChatCompletionRequest, bare_model: str) -> ChatCompletionResponse:
        payload = self._build_chat_payload(request, bare_model)

        async with httpx.AsyncClient(timeout=120) as client:
            resp = await client.post(f"{self.base_url}/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()

        content = data.get("message", {}).get("content", "")
        done_reason = data.get("done_reason", "stop")
        finish_reason = "stop" if done_reason in ("stop", "eos") else done_reason

        usage = UsageInfo(
            prompt_tokens=data.get("prompt_eval_count", 0),
            completion_tokens=data.get("eval_count", 0),
            total_tokens=data.get("prompt_eval_count", 0) + data.get("eval_count", 0),
        )
        return ChatCompletionResponse(
            id=f"chatcmpl-{uuid.uuid4().hex}",
            model=request.model,
            choices=[
                ChatChoice(
                    message=ChatMessage(role="assistant", content=content),
                    finish_reason=finish_reason,
                )
            ],
            usage=usage,
        )

    async def chat_stream(
        self, request: ChatCompletionRequest, bare_model: str
    ) -> AsyncIterator[str]:
        payload = self._build_chat_payload(request, bare_model)
        payload["stream"] = True

        chunk_id = f"chatcmpl-{uuid.uuid4().hex}"
        created = int(time.time())

        def _make_chunk(delta: DeltaMessage, finish_reason=None, usage=None) -> str:
            chunk = ChatCompletionChunk(
                id=chunk_id,
                created=created,
                model=request.model,
                choices=[
                    ChatCompletionChunkChoice(
                        index=0,
                        delta=delta,
                        finish_reason=finish_reason,
                    )
                ],
                usage=usage,
            )
            return f"data: {chunk.model_dump_json(exclude_none=True)}\n\n"

        async with httpx.AsyncClient(timeout=300) as client:
            async with client.stream("POST", f"{self.base_url}/api/chat", json=payload) as resp:
                resp.raise_for_status()
                first = True
                async for line in resp.aiter_lines():
                    if not line.strip():
                        continue
                    try:
                        data = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    if first:
                        yield _make_chunk(DeltaMessage(role="assistant"))
                        first = False

                    done = data.get("done", False)
                    content = data.get("message", {}).get("content", "")

                    if not done and content:
                        yield _make_chunk(DeltaMessage(content=content))
                    elif done:
                        done_reason = data.get("done_reason", "stop")
                        finish_reason = "stop" if done_reason in ("stop", "eos") else done_reason
                        usage = UsageInfo(
                            prompt_tokens=data.get("prompt_eval_count", 0),
                            completion_tokens=data.get("eval_count", 0),
                            total_tokens=data.get("prompt_eval_count", 0) + data.get("eval_count", 0),
                        )
                        yield _make_chunk(DeltaMessage(), finish_reason=finish_reason, usage=usage)

        yield "data: [DONE]\n\n"

    async def embed(self, request: EmbeddingRequest, bare_model: str) -> EmbeddingResponse:
        inputs = request.input if isinstance(request.input, list) else [request.input]
        # Convert list[int] or list[list[int]] to strings if needed
        str_inputs = [str(i) if not isinstance(i, str) else i for i in inputs]

        async with httpx.AsyncClient(timeout=60) as client:
            resp = await client.post(
                f"{self.base_url}/api/embed",
                json={"model": bare_model, "input": str_inputs},
            )
            resp.raise_for_status()
            data = resp.json()

        embeddings = data.get("embeddings", [])
        data_objects = [EmbeddingObject(embedding=emb, index=i) for i, emb in enumerate(embeddings)]
        return EmbeddingResponse(model=request.model, data=data_objects)

    async def list_models(self) -> ModelListResponse:
        try:
            async with httpx.AsyncClient(timeout=10) as client:
                resp = await client.get(f"{self.base_url}/api/tags")
                resp.raise_for_status()
                data = resp.json()
            models = [
                ModelObject(id=f"ollama/{m['name']}", owned_by="ollama")
                for m in data.get("models", [])
            ]
            return ModelListResponse(data=models)
        except Exception:
            return ModelListResponse(data=[])
