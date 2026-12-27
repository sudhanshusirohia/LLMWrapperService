from __future__ import annotations

import asyncio
import json
import logging
import os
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

logger = logging.getLogger(__name__)

KNOWN_MODELS = [
    "claude-fable-5-2",
    "claude-opus-5-6",
    "claude-sonnet-5-6",
    "claude-haiku-5-5",
    "claude-opus-4-6",
    "claude-sonnet-4-6",
    "claude-haiku-4-5-20251001",
    "fable",
    "opus",
    "sonnet",
    "haiku",
]


def _extract_content(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.text or "" for p in content if hasattr(p, "text"))
    return ""


def _format_messages(messages) -> tuple[str, str | None]:
    """
    Convert OpenAI messages list → (prompt_text, system_text).
    Multi-turn is rendered as Human:/Assistant: turns.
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

    prompt = "\n\n".join(conv_parts)
    system = "\n\n".join(system_parts) or None
    return prompt, system


async def _log_claude_env() -> None:
    """Run diagnostic commands and log output before each claude -p invocation."""
    debug_proc = await asyncio.create_subprocess_shell(
        "which claude; whoami; echo $HOME; env | grep -i anthropic",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    out, err = await debug_proc.communicate()
    logger.debug("claude-env-debug: %s", out.decode().strip())
    if err.strip():
        logger.debug("claude-env-debug stderr: %s", err.decode().strip())


def _clean_env() -> dict:
    """Return os.environ without CLAUDECODE so nested claude CLI calls work."""
    env = os.environ.copy()
    env.pop("CLAUDECODE", None)
    return env


def _build_cmd(bare_model: str, system: str | None, stream: bool) -> list[str]:
    cmd = [
        settings.claude_cli,
        "-p",  # the prompt arrives on stdin
        "--no-session-persistence",
        # Text only: no tools, MCP servers, hooks, skills or CLAUDE.md files.
        "--tools", "",
        "--strict-mcp-config",
        "--safe-mode",
        "--output-format", "stream-json" if stream else "json",
    ]
    if stream:
        cmd += ["--verbose", "--include-partial-messages"]
    if bare_model:
        cmd += ["--model", bare_model]
    if system:
        cmd += ["--append-system-prompt", system]
    return cmd


def _parse_usage(u: dict) -> UsageInfo:
    inp = u.get("input_tokens", 0)
    out = u.get("output_tokens", 0)
    return UsageInfo(prompt_tokens=inp, completion_tokens=out, total_tokens=inp + out)


class ClaudeBackend(BackendBase):

    async def chat(self, request: ChatCompletionRequest, bare_model: str) -> ChatCompletionResponse:
        prompt, system = _format_messages(request.messages)
        cmd = _build_cmd(bare_model, system, stream=False)

        await _log_claude_env()
        code, stdout, stderr = await cli.run(cmd, prompt, 120, _clean_env())

        if code != 0:
            raise RuntimeError(
                f"claude CLI error (exit {code}): "
                f"stderr={stderr[:500]!r} stdout={stdout[:500]!r}"
            )

        result_text = ""
        usage = UsageInfo()

        # Output is a single JSON object (the result)
        raw = stdout.strip()
        for line in raw.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
                if event.get("type") == "result":
                    result_text = event.get("result", "")
                    usage = _parse_usage(event.get("usage", {}))
                    break
                elif event.get("type") == "assistant":
                    # Fallback: grab text from message content
                    for block in event.get("message", {}).get("content", []):
                        if block.get("type") == "text":
                            result_text += block.get("text", "")
                    usage = _parse_usage(event.get("message", {}).get("usage", {}))
            except json.JSONDecodeError:
                continue

        if not result_text:
            result_text = raw  # last-resort fallback

        return ChatCompletionResponse(
            id=f"chatcmpl-{uuid.uuid4().hex}",
            model=request.model,
            choices=[ChatChoice(
                message=ChatMessage(role="assistant", content=result_text),
                finish_reason="stop",
            )],
            usage=usage,
        )

    async def chat_stream(
        self, request: ChatCompletionRequest, bare_model: str
    ) -> AsyncIterator[str]:
        prompt, system = _format_messages(request.messages)
        cmd = _build_cmd(bare_model, system, stream=True)

        await _log_claude_env()
        chunk_id = f"chatcmpl-{uuid.uuid4().hex}"
        created = int(time.time())

        def _sse(delta: DeltaMessage, finish_reason=None, usage=None) -> str:
            chunk = ChatCompletionChunk(
                id=chunk_id,
                created=created,
                model=request.model,
                choices=[ChatCompletionChunkChoice(
                    index=0, delta=delta, finish_reason=finish_reason,
                )],
                usage=usage,
            )
            return f"data: {chunk.model_dump_json(exclude_none=True)}\n\n"

        opening = _sse(DeltaMessage(role="assistant"))
        started = False
        finished = False

        # claude -p --output-format stream-json --include-partial-messages emits NDJSON.
        # Each "assistant" event may contain the *cumulative* text so far, so we track
        # last_text and only emit the delta.
        last_text = ""

        async with cli.start(cmd, _clean_env()) as proc:
            proc.stdin.write(prompt.encode())
            await proc.stdin.drain()
            proc.stdin.close()

            async for raw_line in proc.stdout:
                line = raw_line.decode().strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue

                etype = event.get("type")

                # A failed call reports the error as assistant text, then in the result.
                if etype == "assistant" and event.get("error"):
                    continue
                if etype == "result" and event.get("is_error"):
                    reason = event.get("result") or event.get("subtype")
                    raise RuntimeError(f"claude CLI error: {reason}")

                if etype == "assistant":
                    for block in event.get("message", {}).get("content", []):
                        if block.get("type") == "text":
                            full = block.get("text", "")
                            delta = full[len(last_text):]
                            if delta:
                                if not started:
                                    started = True
                                    yield opening
                                yield _sse(DeltaMessage(content=delta))
                            last_text = full

                elif etype == "result":
                    usage = _parse_usage(event.get("usage", {}))
                    if not started:
                        started = True
                        yield opening
                    finished = True
                    yield _sse(DeltaMessage(), finish_reason="stop", usage=usage)

            await proc.wait()
            if not finished:
                stderr = (await proc.stderr.read()).decode().strip()
                raise RuntimeError(
                    f"claude CLI error (exit {proc.returncode}): {stderr[-500:] or 'no result'}"
                )
        yield "data: [DONE]\n\n"

    async def list_models(self) -> ModelListResponse:
        return ModelListResponse(data=[
            ModelObject(id=f"claude/{m}", owned_by="anthropic")
            for m in KNOWN_MODELS
        ])
