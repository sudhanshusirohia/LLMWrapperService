from __future__ import annotations

import httpx
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from backends import resolve
from models import ChatCompletionRequest

router = APIRouter()


def _reraise_as_http(exc: Exception) -> None:
    if isinstance(exc, httpx.HTTPStatusError):
        raise HTTPException(status_code=exc.response.status_code, detail=str(exc))
    if isinstance(exc, asyncio.TimeoutError):
        raise HTTPException(status_code=504, detail="Backend CLI timed out")
    raise HTTPException(status_code=500, detail=str(exc))


import asyncio


@router.post("/v1/chat/completions", response_model=None)
async def chat_completions(request: ChatCompletionRequest):
    backend, bare_model = resolve(request.model)

    if request.stream:
        stream = backend.chat_stream(request, bare_model)
        # Fetch the first chunk before responding, so a backend that fails up
        # front returns an HTTP error instead of a 200 with a broken stream.
        try:
            first_chunk = await anext(stream)
        except Exception as exc:
            _reraise_as_http(exc)

        async def event_generator():
            try:
                yield first_chunk
                async for chunk in stream:
                    yield chunk
            except Exception as exc:
                _reraise_as_http(exc)

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    try:
        return await backend.chat(request, bare_model)
    except HTTPException:
        raise
    except Exception as exc:
        _reraise_as_http(exc)
