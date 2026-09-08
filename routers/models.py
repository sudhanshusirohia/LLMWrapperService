from __future__ import annotations

import asyncio

from fastapi import APIRouter

from backends.claude_backend import ClaudeBackend
from backends.codex_backend import CodexBackend
from backends.ollama_backend import OllamaBackend
from models import ModelListResponse

router = APIRouter()

_claude = ClaudeBackend()
_codex = CodexBackend()
_ollama = OllamaBackend()


@router.get("/v1/models", response_model=ModelListResponse)
async def list_models():
    results = await asyncio.gather(
        _claude.list_models(),
        _codex.list_models(),
        _ollama.list_models(),
        return_exceptions=True,
    )
    all_models = []
    for r in results:
        if isinstance(r, ModelListResponse):
            all_models.extend(r.data)
    return ModelListResponse(data=all_models)
