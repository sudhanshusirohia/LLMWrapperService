from __future__ import annotations

"""
POST /v1/images/edit — stub endpoint.

Image generation/editing is not supported by CLI-based backends (claude, codex).
Returns HTTP 501 with a clear message so callers know to use a different provider.
"""

from fastapi import APIRouter, HTTPException

router = APIRouter()


@router.post("/v1/images/edit")
async def images_edit():
    raise HTTPException(
        status_code=501,
        detail=(
            "Image generation is not supported by the LLM Gateway CLI backends. "
            "Use FLOORPLAN_PROVIDER=openai for image rendering, or run a local "
            "image-generation model via Ollama."
        ),
    )
