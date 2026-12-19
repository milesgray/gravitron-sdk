#!/usr/bin/env python3
"""
Internal command lifecycle for AgentAPIClient.

One pipeline for every agentapi command that yields a response model:
build invocation -> run via ProcessRunner -> classify outcome -> record telemetry
-> map to ConversationResponse / SendMessageResponse.

Sync and async entry points differ only in how the runner is called.
"""

from __future__ import annotations

import asyncio
import logging
import time
from enum import Enum
from typing import Any, Callable, Optional, Tuple

from pydantic import BaseModel, ConfigDict

from gravitron.models import ConversationResponse, SendMessageResponse
from gravitron.process_runner import ProcessInvocation, ProcessResult, ProcessRunner


class CommandKind(str, Enum):
    """agentapi sub-command; the value is the CLI verb used in timeout messages."""

    NEW_CONVERSATION = "new-conversation"
    SEND_MESSAGE = "send-message"


class OutcomeStatus(str, Enum):
    SUCCESS = "success"
    TIMEOUT = "timeout"
    NONZERO_EXIT = "nonzero_exit"
    EXCEPTION = "exception"


class CommandSpec(BaseModel):
    """Everything the lifecycle needs to know about one command besides the invocation."""

    model_config = ConfigDict(extra="ignore", arbitrary_types_allowed=True)

    kind: CommandKind
    prompt: str
    timeout_seconds: int
    model: Any = None
    profile: Optional[str] = None
    recipient_id: Optional[str] = None


class CommandOutcome(BaseModel):
    """Classified result of one command run."""

    model_config = ConfigDict(extra="ignore")

    status: OutcomeStatus
    raw: str = ""
    returncode: Optional[int] = None
    error: Optional[str] = None
    conversation_id: Optional[str] = None
    duration_ms: float = 0.0

    @property
    def success(self) -> bool:
        return self.status == OutcomeStatus.SUCCESS

    @property
    def timed_out(self) -> bool:
        return self.status == OutcomeStatus.TIMEOUT


logger = logging.getLogger(__name__)

TelemetrySink = Callable[..., None]


class CommandLifecycle:
    """Runs a CommandSpec through the ProcessRunner and returns a classified outcome."""

    def __init__(
        self,
        runner: ProcessRunner,
        record_telemetry: TelemetrySink,
        extract_conversation_id: Callable[[str], Optional[str]],
    ) -> None:
        self._runner = runner
        self._record = record_telemetry
        self._extract_id = extract_conversation_id

    def run(
        self, spec: CommandSpec, build: Callable[[], ProcessInvocation]
    ) -> CommandOutcome:
        invocation, failed = self._build(spec, build)
        if invocation is None:
            return failed  # type: ignore[return-value]
        t0 = time.monotonic()
        result: Optional[ProcessResult] = None
        exc: Optional[BaseException] = None
        try:
            result = self._runner.run(invocation)
        except Exception as e:  # TimeoutError handled in _settle
            exc = e
        return self._settle(spec, result, exc, (time.monotonic() - t0) * 1000)

    async def run_async(
        self, spec: CommandSpec, build: Callable[[], ProcessInvocation]
    ) -> CommandOutcome:
        invocation, failed = self._build(spec, build)
        if invocation is None:
            return failed  # type: ignore[return-value]
        t0 = time.monotonic()
        result: Optional[ProcessResult] = None
        exc: Optional[BaseException] = None
        try:
            result = await self._runner.run_async(invocation)
        except Exception as e:
            exc = e
        return self._settle(spec, result, exc, (time.monotonic() - t0) * 1000)

    def _build(
        self, spec: CommandSpec, build: Callable[[], ProcessInvocation]
    ) -> Tuple[Optional[ProcessInvocation], Optional[CommandOutcome]]:
        try:
            return build(), None
        except Exception as exc:
            return None, self._settle(spec, None, exc, 0.0)

    def _settle(
        self,
        spec: CommandSpec,
        result: Optional[ProcessResult],
        exc: Optional[BaseException],
        duration_ms: float,
    ) -> CommandOutcome:
        if isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
            result, exc = ProcessResult(returncode=124, timed_out=True), None
        outcome = self._classify(spec, result, exc, duration_ms)
        self._record_outcome(spec, outcome)
        return outcome

    def _classify(
        self,
        spec: CommandSpec,
        result: Optional[ProcessResult],
        exc: Optional[BaseException],
        duration_ms: float,
    ) -> CommandOutcome:
        if exc is not None or result is None:
            return CommandOutcome(
                status=OutcomeStatus.EXCEPTION, error=str(exc), duration_ms=duration_ms
            )
        raw = result.stdout.strip()
        err = result.stderr.strip()
        base = dict(raw=raw, returncode=result.returncode, duration_ms=duration_ms)
        if result.timed_out:
            msg = f"agentapi {spec.kind.value} timed out after {spec.timeout_seconds}s"
            return CommandOutcome(status=OutcomeStatus.TIMEOUT, error=msg, **base)
        if result.returncode == 0:
            cid = (
                self._extract_id(raw)
                if spec.kind == CommandKind.NEW_CONVERSATION
                else None
            )
            return CommandOutcome(status=OutcomeStatus.SUCCESS, conversation_id=cid, **base)
        msg = err or raw or f"Process exited with code {result.returncode}"
        return CommandOutcome(status=OutcomeStatus.NONZERO_EXIT, error=msg, **base)

    def _record_outcome(self, spec: CommandSpec, outcome: CommandOutcome) -> None:
        kwargs: dict = dict(
            prompt=spec.prompt,
            output=outcome.raw,
            duration_ms=outcome.duration_ms,
            success=outcome.success,
        )
        if outcome.timed_out:
            kwargs["timed_out"] = True
        if outcome.error is not None:
            kwargs["error"] = outcome.error
        if spec.kind == CommandKind.NEW_CONVERSATION:
            kwargs["model"] = spec.model
            kwargs["profile"] = spec.profile
            if outcome.conversation_id:
                kwargs["conversation_id"] = outcome.conversation_id
        else:
            kwargs["conversation_id"] = spec.recipient_id
        try:
            self._record(**kwargs)
        except Exception:
            logger.exception("telemetry sink failed for %s", spec.kind.value)


def to_conversation_response(outcome: CommandOutcome) -> ConversationResponse:
    if outcome.status == OutcomeStatus.EXCEPTION:
        return ConversationResponse(success=False, error=outcome.error)
    if outcome.success:
        return ConversationResponse(
            success=True,
            conversation_id=outcome.conversation_id,
            output=outcome.raw,
            raw_output=outcome.raw,
            returncode=outcome.returncode,
        )
    return ConversationResponse(
        success=False,
        error=outcome.error,
        raw_output=outcome.raw,
        timed_out=outcome.timed_out,
        returncode=outcome.returncode,
    )


def to_send_message_response(spec: CommandSpec, outcome: CommandOutcome) -> SendMessageResponse:
    rid = spec.recipient_id or ""
    if outcome.status == OutcomeStatus.EXCEPTION:
        return SendMessageResponse(success=False, recipient_id=rid, error=outcome.error)
    if outcome.success:
        return SendMessageResponse(
            success=True, recipient_id=rid, output=outcome.raw, returncode=outcome.returncode
        )
    return SendMessageResponse(
        success=False,
        recipient_id=rid,
        error=outcome.error,
        timed_out=outcome.timed_out,
        returncode=outcome.returncode,
    )
