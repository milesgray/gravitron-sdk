#!/usr/bin/env python3
"""
Process-runner ports & adapters seam for executing local CLI binaries.
Provides strongly typed Pydantic v2 invocation/result models, a production
subprocess adapter, and an in-memory fake adapter for deterministic testing.
"""

from __future__ import annotations

import asyncio
from collections import deque
import subprocess
from typing import Callable, Deque, Dict, List, Optional, Protocol, Sequence, Union, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field


class ProcessInvocation(BaseModel):
    """Specification for a single CLI process invocation."""

    model_config = ConfigDict(extra="ignore")

    cmd: List[str]
    cwd: Optional[str] = None
    env: Optional[Dict[str, str]] = None
    timeout_seconds: Optional[float] = None


class ProcessResult(BaseModel):
    """Captured result from a completed or timed-out CLI process."""

    model_config = ConfigDict(extra="ignore")

    returncode: int = 0
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False


@runtime_checkable
class ProcessRunner(Protocol):
    """Port for synchronous and asynchronous process execution."""

    def run(self, invocation: ProcessInvocation) -> ProcessResult: ...

    async def run_async(self, invocation: ProcessInvocation) -> ProcessResult: ...


def _decode_output(data: Union[bytes, str, None]) -> str:
    if data is None:
        return ""
    if isinstance(data, bytes):
        return data.decode("utf-8", errors="replace")
    return data


class SubprocessRunner:
    """Production ProcessRunner backed by stdlib subprocess and asyncio.subprocess."""

    def run(self, invocation: ProcessInvocation) -> ProcessResult:
        try:
            completed = subprocess.run(
                invocation.cmd,
                cwd=invocation.cwd,
                env=invocation.env,
                capture_output=True,
                text=True,
                timeout=invocation.timeout_seconds,
            )
            return ProcessResult(
                returncode=completed.returncode,
                stdout=completed.stdout or "",
                stderr=completed.stderr or "",
                timed_out=False,
            )
        except subprocess.TimeoutExpired as exc:
            return ProcessResult(
                returncode=124,
                stdout=_decode_output(exc.stdout),
                stderr=_decode_output(exc.stderr),
                timed_out=True,
            )

    async def run_async(self, invocation: ProcessInvocation) -> ProcessResult:
        proc = await asyncio.create_subprocess_exec(
            *invocation.cmd,
            cwd=invocation.cwd,
            env=invocation.env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout_bytes, stderr_bytes = await asyncio.wait_for(
                proc.communicate(),
                timeout=invocation.timeout_seconds,
            )
            return ProcessResult(
                returncode=proc.returncode if proc.returncode is not None else 0,
                stdout=_decode_output(stdout_bytes),
                stderr=_decode_output(stderr_bytes),
                timed_out=False,
            )
        except asyncio.TimeoutError:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()
            return ProcessResult(
                returncode=124,
                stdout="",
                stderr="",
                timed_out=True,
            )
        except asyncio.CancelledError:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()
            raise


class FakeProcessRunner:
    """In-memory ProcessRunner for deterministic unit and integration tests."""

    def __init__(
        self,
        responses: Optional[Sequence[Union[ProcessResult, BaseException]]] = None,
        handler: Optional[Callable[[ProcessInvocation], Union[ProcessResult, BaseException]]] = None,
        default_result: Optional[ProcessResult] = None,
        delay_seconds: float = 0.0,
    ):
        self._responses: Deque[Union[ProcessResult, BaseException]] = deque(responses or [])
        self._handler = handler
        self._default_result = default_result
        self._delay_seconds = delay_seconds
        self.invocations: List[ProcessInvocation] = []

    def enqueue(self, item: Union[ProcessResult, BaseException]) -> None:
        """Queue a scripted ProcessResult or exception for the next invocation."""
        self._responses.append(item)

    def _resolve(self, invocation: ProcessInvocation) -> ProcessResult:
        if self._responses:
            outcome = self._responses.popleft()
        elif self._handler is not None:
            outcome = self._handler(invocation)
        else:
            outcome = self._default_result if self._default_result is not None else ProcessResult()

        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    def run(self, invocation: ProcessInvocation) -> ProcessResult:
        self.invocations.append(invocation)
        return self._resolve(invocation)

    async def run_async(self, invocation: ProcessInvocation) -> ProcessResult:
        self.invocations.append(invocation)
        if self._delay_seconds > 0:
            await asyncio.sleep(self._delay_seconds)
        return self._resolve(invocation)
