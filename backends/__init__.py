from __future__ import annotations

from config import settings
from backends.base import BackendBase


def _get_registry() -> dict[str, BackendBase]:
    from backends.claude_backend import ClaudeBackend
    from backends.codex_backend import CodexBackend
    from backends.gemini_backend import GeminiBackend
    from backends.ollama_backend import OllamaBackend

    return {
        "claude": ClaudeBackend(),
        "codex": CodexBackend(),
        "gemini": GeminiBackend(),
        "ollama": OllamaBackend(),
    }


_registry: dict[str, BackendBase] | None = None


def _registry_instance() -> dict[str, BackendBase]:
    global _registry
    if _registry is None:
        _registry = _get_registry()
    return _registry


def resolve(model: str) -> tuple[BackendBase, str]:
    """
    Split 'prefix/bare_model' → (backend, bare_model).
    Falls back to DEFAULT_BACKEND if no recognized prefix.
    """
    registry = _registry_instance()

    if "/" in model:
        prefix, bare = model.split("/", 1)
        if prefix in registry:
            return registry[prefix], bare

    default = settings.default_backend.lower()
    return registry.get(default, registry["claude"]), model
