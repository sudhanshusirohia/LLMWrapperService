from __future__ import annotations

import asyncio

from fastapi import APIRouter

from backends import _registry_instance
from models import ModelListResponse

router = APIRouter()

@router.get("/v1/models", response_model=ModelListResponse)
async def list_models():
    results = await asyncio.gather(
        *(backend.list_models() for backend in _registry_instance().values()),
        return_exceptions=True,
    )
    all_models = []
    for r in results:
        if isinstance(r, ModelListResponse):
            all_models.extend(r.data)
    return ModelListResponse(data=all_models)
