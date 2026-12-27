from __future__ import annotations

import json
import os
import tempfile
import time
import uuid
from typing import AsyncIterator

from backends import cli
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
    "gpt-6.3-astra",
    "gpt-6.2-astra",
    "gpt-6.2-sol",
    "gpt-6.1-terra",
    "gpt-6.1-sol",
    "gpt-6-astra",
    "gpt-6-sol",
    "gpt-6-luna",
    "gpt-5.6-luna",
]


def _extract_content(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.text or "" for p in content if hasattr(p, "text"))
    return ""


def _format_messages(messages) -> str:
    """
    Flatten OpenAI messages into a single prompt string for codex exec.
    System content is prepended. Multi-turn rendered as Human:/Assistant: turns.
    """
    system_parts: list[str] = []
    conv_parts: list[str] = []

    for msg in messages:
        text = _extract_content(msg.content)
        if msg.role == "system":
            system_parts.append(text)
        elif msg.role == "user":
            conv_parts.append(f"Human: {text}")
        elif msg.role == "assistant":
            conv_parts.append(f"Assistant: {text}")

    parts: list[str] = []
    if system_parts:
        parts.append("System instructions: " + "\n".join(system_parts))
    parts.extend(conv_parts)
    return "\n\n".join(parts)


# Everything that lets Codex act rather than write text.
DISABLED = (
    "shell_tool", "unified_exec", "apps", "plugins", "hooks", "multi_agent",
    "browser_use", "browser_use_external", "computer_use", "in_app_browser",
    "image_generation", "view_image", "goals", "code_mode_host", "sleep_tool",
)


def _build_cmd(bare_model: str, output_file: str) -> list[str]:
    cmd = [
        settings.codex_cli, "exec", "-",  # the prompt arrives on stdin
        "-o", output_file,
        "--json",
        "--ephemeral",  # keep no transcript in ~/.codex
        "--ignore-user-config",  # no MCP servers or personal settings
        "--ignore-rules",
        "--skip-git-repo-check",  # it runs in an empty folder
        "--sandbox", "read-only",
        "--no-subagents",
        "-c", 'web_search="disabled"',
    ]
    for feature in DISABLED:
        cmd += ["--disable", feature]
    if bare_model:
        cmd += ["-m", bare_model]
    return cmd


def _failure_reason(stdout: str, stderr: str) -> str:
    """Pick the error message out of codex's JSON events, else fall back to stderr."""
    reason = ""
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        if event.get("type") == "error":
            reason = event.get("message") or reason
        elif event.get("type") == "turn.failed":
            reason = (event.get("error") or {}).get("message") or reason
    return reason or stderr.strip()[-500:] or "no error output"


class CodexBackend(BackendBase):

    async def chat(self, request: ChatCompletionRequest, bare_model: str) -> ChatCompletionResponse:
        prompt = _format_messages(request.messages)

        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            tmp_path = f.name

        try:
            cmd = _build_cmd(bare_model, tmp_path)
            code, stdout, stderr = await cli.run(cmd, prompt, 180)
            if code != 0:
                raise RuntimeError(
                    f"codex CLI error (exit {code}): "
                    f"stderr={stderr[:500]!r} stdout={stdout[:500]!r}"
                )

            if proc.returncode != 0:
                raise RuntimeError(
                    f"codex CLI error (exit {proc.returncode}): "
                    f"{_failure_reason(stdout.decode(), stderr.decode())}"
                )

            # Prefer -o output file (just the last assistant message)
            result_text = ""
            if os.path.exists(tmp_path):
                with open(tmp_path) as f:
                    result_text = f.read().strip()

            # Fallback: parse stdout JSON events
            if not result_text:
                raw = stdout.strip()
                for line in raw.splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        event = json.loads(line)
                        for key in ("response", "result", "content", "message", "output", "text"):
                            val = event.get(key)
                            if isinstance(val, str) and val:
                                result_text = val
                                break
                    except json.JSONDecodeError:
                        # Plain text line — accumulate
                        result_text += line + "\n"

            result_text = result_text.strip() or stdout.strip()

        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

        return ChatCompletionResponse(
            id=f"chatcmpl-{uuid.uuid4().hex}",
            model=request.model,
            choices=[ChatChoice(
                message=ChatMessage(role="assistant", content=result_text),
                finish_reason="stop",
            )],
        )

    async def chat_stream(
        self, request: ChatCompletionRequest, bare_model: str
    ) -> AsyncIterator[str]:
        # codex exec doesn't have a streaming mode — run non-streaming and emit as one chunk
        response = await self.chat(request, bare_model)
        text = response.choices[0].message.content or ""

        chunk_id = f"chatcmpl-{uuid.uuid4().hex}"
        created = int(time.time())

        def _sse(delta: DeltaMessage, finish_reason=None) -> str:
            chunk = ChatCompletionChunk(
                id=chunk_id,
                created=created,
                model=request.model,
                choices=[ChatCompletionChunkChoice(
                    index=0, delta=delta, finish_reason=finish_reason,
                )],
            )
            return f"data: {chunk.model_dump_json(exclude_none=True)}\n\n"

        yield _sse(DeltaMessage(role="assistant"))
        yield _sse(DeltaMessage(content=text))
        yield _sse(DeltaMessage(), finish_reason="stop")
        yield "data: [DONE]\n\n"

    async def list_models(self) -> ModelListResponse:
        return ModelListResponse(data=[
            ModelObject(id=f"codex/{m}", owned_by="openai")
            for m in KNOWN_MODELS
        ])
