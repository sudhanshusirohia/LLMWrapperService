from __future__ import annotations

from fastapi import APIRouter, HTTPException

from backends import resolve
from models import EmbeddingRequest, EmbeddingResponse
from routers.chat import _reraise_as_http

router = APIRouter()


@router.post("/v1/embeddings", response_model=EmbeddingResponse)
async def embeddings(request: EmbeddingRequest):
    backend, bare_model = resolve(request.model)

    try:
        return await backend.embed(request, bare_model)
    except NotImplementedError:
        raise HTTPException(
            status_code=400,
            detail=f"Embeddings not supported by backend for model '{request.model}'",
        )
    except HTTPException:
        raise
    except Exception as exc:
        _reraise_as_http(exc)
