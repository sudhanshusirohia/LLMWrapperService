from __future__ import annotations

"""
POST /v1/structured  — vision + structured JSON output via claude or codex CLI.

Mirrors the request shape expected by floorplan-service's CodexProvider:
  multipart/form-data
    prompt          str
    instructions    str   (system instructions)
    schema_json     str   (JSON Schema for the response object)
    model           str   (optional; prefix selects backend:
                           "claude/sonnet" → claude CLI,
                           "codex/o3"      → codex CLI,
                           bare name       → claude CLI by default)
    reasoning_effort str  (optional, e.g. "high")
    images          UploadFile[]  (zero or more image files)

Returns:
  { "output": { ... } }   — validated against schema_json
"""

import asyncio
import base64
import json
import os
import tempfile
from typing import Annotated

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from config import settings

router = APIRouter()


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _split_model(model: str) -> tuple[str, str]:
    """Return (backend_prefix, bare_model). Defaults to 'claude'."""
    if "/" in model:
        prefix, bare = model.split("/", 1)
        if prefix in ("claude", "codex"):
            return prefix, bare
    return "claude", model


async def _run(cmd: list[str], stdin_bytes: bytes | None = None, timeout: int = 300) -> str:
    """Run a subprocess and return stdout text, raising HTTPException on failure."""
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE if stdin_bytes is not None else None,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(
            proc.communicate(input=stdin_bytes),
            timeout=timeout,
        )
    except asyncio.TimeoutError:
        raise HTTPException(status_code=504, detail=f"{cmd[0]} CLI timed out after {timeout}s")
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail=f"{cmd[0]} CLI not found: {cmd[0]!r}")

    if proc.returncode != 0:
        err = stderr.decode()[:600]
        raise HTTPException(status_code=500, detail=f"{cmd[0]} CLI error (exit {proc.returncode}): {err}")

    return stdout.decode()


def _extract_result_from_ndjson(raw: str) -> str | None:
    """Parse NDJSON output from claude and return the result text."""
    fallback: str | None = None
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("type") == "result":
            return event.get("result", "")
        if event.get("type") == "assistant" and fallback is None:
            for block in event.get("message", {}).get("content", []):
                if block.get("type") == "text":
                    fallback = block.get("text", "")
    return fallback


# ─────────────────────────────────────────────────────────────────────────────
# Claude backend
# ─────────────────────────────────────────────────────────────────────────────

async def _claude_structured(
    prompt: str,
    instructions: str,
    schema_json: str,
    bare_model: str,
    images: list[UploadFile],
) -> dict:
    """
    Use  claude -p --input-format stream-json --json-schema <schema>
    to get a schema-constrained JSON response with optional image inputs.
    """
    content_parts: list[dict] = [{"type": "text", "text": prompt}]
    for upload in images:
        raw = await upload.read()
        media_type = upload.content_type or "image/png"
        content_parts.append({
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": media_type,
                "data": base64.b64encode(raw).decode(),
            },
        })

    stdin_payload = json.dumps({
        "type": "user",
        "message": {"role": "user", "content": content_parts},
    }).encode()

    cmd = [
        settings.claude_cli,
        "-p",
        "--input-format", "stream-json",
        "--output-format", "json",
        "--json-schema", schema_json,
        "--no-session-persistence",
        "--append-system-prompt", instructions,
    ]
    if bare_model:
        cmd += ["--model", bare_model]

    raw = await _run(cmd, stdin_bytes=stdin_payload, timeout=300)
    result_text = _extract_result_from_ndjson(raw)

    if result_text is None:
        raise HTTPException(status_code=500, detail="claude CLI returned no result")

    try:
        return json.loads(result_text)
    except json.JSONDecodeError:
        raise HTTPException(
            status_code=500,
            detail=f"claude output was not valid JSON: {result_text[:300]}",
        )


# ─────────────────────────────────────────────────────────────────────────────
# Codex backend
# ─────────────────────────────────────────────────────────────────────────────

async def _codex_structured(
    prompt: str,
    instructions: str,
    schema_json: str,
    bare_model: str,
    images: list[UploadFile],
) -> dict:
    """
    Use  codex exec --output-schema <schema_file> -o <output_file>
    to get a schema-constrained JSON response.

    Note: codex exec does not support image inputs; image data is ignored.
    Use the claude backend for vision tasks.
    """
    if images:
        # Codex doesn't support vision; warn but proceed with text-only
        prompt = f"[Note: {len(images)} image(s) provided but not supported by codex backend]\n\n{prompt}"

    full_prompt = f"{instructions}\n\n{prompt}"

    schema_tmp = output_tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as sf:
            sf.write(schema_json)
            schema_tmp = sf.name
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as of:
            output_tmp = of.name

        cmd = [
            settings.codex_cli,
            "exec", full_prompt,
            "--output-schema", schema_tmp,
            "-o", output_tmp,
            "--json",
        ]
        if bare_model:
            cmd += ["-m", bare_model]

        await _run(cmd, stdin_bytes=None, timeout=300)

        with open(output_tmp) as f:
            content = f.read().strip()

        if not content:
            raise HTTPException(status_code=500, detail="codex CLI returned no output")

        try:
            return json.loads(content)
        except json.JSONDecodeError:
            raise HTTPException(
                status_code=500,
                detail=f"codex output was not valid JSON: {content[:300]}",
            )
    finally:
        for p in (schema_tmp, output_tmp):
            if p:
                try:
                    os.unlink(p)
                except OSError:
                    pass


# ─────────────────────────────────────────────────────────────────────────────
# Endpoint
# ─────────────────────────────────────────────────────────────────────────────

@router.post("/v1/structured")
async def structured_parse(
    prompt: Annotated[str, Form()],
    instructions: Annotated[str, Form()],
    schema_json: Annotated[str, Form()],
    model: Annotated[str, Form()] = "",
    reasoning_effort: Annotated[str, Form()] = "high",
    images: Annotated[list[UploadFile], File()] = [],
):
    backend, bare_model = _split_model(model)

    if backend == "codex":
        output = await _codex_structured(prompt, instructions, schema_json, bare_model, images)
    else:
        output = await _claude_structured(prompt, instructions, schema_json, bare_model, images)

    return {"output": output}
