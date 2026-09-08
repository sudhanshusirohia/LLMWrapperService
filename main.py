from __future__ import annotations

import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv

load_dotenv()  # Load .env before importing config

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from routers import chat, completions, embeddings, images, models as models_router, structured


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield


app = FastAPI(
    title="LLM Gateway",
    description="OpenAI-compatible API gateway for OpenAI, Anthropic, and Ollama",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(chat.router)
app.include_router(completions.router)
app.include_router(embeddings.router)
app.include_router(models_router.router)
app.include_router(structured.router)
app.include_router(images.router)


@app.get("/health")
async def health():
    return {"status": "ok", "service": "llm-gateway"}


@app.get("/")
async def root():
    return {
        "service": "LLM Gateway",
        "version": "1.0.0",
        "endpoints": [
            "GET  /health",
            "GET  /v1/models",
            "POST /v1/chat/completions",
            "POST /v1/completions",
            "POST /v1/embeddings",
            "POST /v1/structured   (vision + schema-constrained JSON via claude CLI)",
            "POST /v1/images/edit  (stub — not supported by CLI backends)",
        ],
        "usage": "Prefix model name with backend: 'claude/sonnet', 'codex/o3', 'ollama/llama3'",
    }


if __name__ == "__main__":
    import uvicorn
    from config import settings

    uvicorn.run(
        "main:app",
        host=settings.host,
        port=settings.port,
        reload=True,
    )
