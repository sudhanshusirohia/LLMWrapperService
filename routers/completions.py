from __future__ import annotations

from fastapi import APIRouter, HTTPException

from backends import resolve
from models import CompletionRequest, CompletionResponse
from routers.chat import _reraise_as_http

router = APIRouter()


@router.post("/v1/completions", response_model=CompletionResponse)
async def completions(request: CompletionRequest):
    backend, bare_model = resolve(request.model)

    try:
        return await backend.complete(request, bare_model)
    except NotImplementedError:
        raise HTTPException(
            status_code=400,
            detail=f"Legacy completions not supported by backend for model '{request.model}'",
        )
    except HTTPException:
        raise
    except Exception as exc:
        _reraise_as_http(exc)
