"""Run an AI command-line tool as a plain text model."""
from __future__ import annotations

import asyncio
import contextlib
import tempfile


@contextlib.asynccontextmanager
async def start(cmd: list[str], env: dict | None = None):
    """Start cmd in an empty folder, so it finds no project files or instructions.

    The process never outlives the block, also after a timeout or a dropped request.
    """
    with tempfile.TemporaryDirectory(prefix="llm-gateway-") as folder:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
            cwd=folder,
            limit=16 * 1024 * 1024,
        )
        try:
            yield proc
        finally:
            if proc.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
                await proc.wait()


async def run(
    cmd: list[str], prompt: str, timeout: int, env: dict | None = None
) -> tuple[int, str, str]:
    """The prompt goes through stdin. Arguments are visible to other programs."""
    async with start(cmd, env) as proc:
        out, err = await asyncio.wait_for(proc.communicate(prompt.encode()), timeout)
        return proc.returncode, out.decode(), err.decode()
