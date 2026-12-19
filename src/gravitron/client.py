#!/usr/bin/env python3
"""
Canonical Python client for the Antigravity AgentAPI CLI.
Provides strongly typed sync and async abstractions, automatic binary location discovery,
live language server environment resolution, and structured JSON response parsing.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import socket
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Type, TypeVar, Union

from pydantic import BaseModel

from gravitron._command_lifecycle import (
    CommandKind,
    CommandLifecycle,
    CommandSpec,
    to_conversation_response,
    to_send_message_response,
)
from gravitron.history import AgentHistoryManager
from gravitron.models import (
    ConversationMetadata,
    ConversationResponse,
    ModelTier,
    SendMessageResponse,
    WorkspaceMetadata,
)
from gravitron.process_runner import (
    ProcessInvocation,
    ProcessRunner,
    SubprocessRunner,
)
from gravitron.telemetry import TelemetryCollector, TelemetryEventStatus

T = TypeVar("T", bound=BaseModel)
logger = logging.getLogger("Antigravity.AgentAPI")

DEFAULT_IDE_BIN = Path.home() / ".gemini" / "antigravity-ide" / "bin" / "agentapi"

UUID_PATTERN = re.compile(r"([a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12})", re.I)
MARKDOWN_JSON_PATTERN = re.compile(r"```(?:json)?\s*\n(.*?)\n```", re.DOTALL)
_WRAPPER_EXEC_RE = re.compile(r'^\s*exec\s+(?:"([^"]+)"|\'([^\']+)\'|(\S+))', re.MULTILINE)


def _is_tcp_port_open(host: str, port: int, timeout: float = 0.25) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _parse_host_port(addr: str) -> Optional[Tuple[str, int]]:
    if not addr or ":" not in addr:
        return None
    host, _, port_str = addr.rpartition(":")
    host = host.strip().strip("[]") or "127.0.0.1"
    try:
        return host, int(port_str.strip())
    except ValueError:
        return None


def resolve_live_antigravity_env(
    base_env: Optional[Dict[str, str]] = None,
    daemon_dirs: Optional[List[Path]] = None,
) -> Dict[str, str]:
    """
    Returns an environment dict for agentapi with a live ANTIGRAVITY_LS_ADDRESS and
    ANTIGRAVITY_CSRF_TOKEN. Automatically refreshes stale values if the Antigravity
    language server restarted on a new ephemeral port after the caller booted.
    """
    env = dict(base_env if base_env is not None else os.environ)
    env.pop("ANTIGRAVITY_CONVERSATION_ID", None)

    current_addr = env.get("ANTIGRAVITY_LS_ADDRESS", "")
    parsed = _parse_host_port(current_addr)
    if parsed and _is_tcp_port_open(parsed[0], parsed[1]):
        return env

    search_dirs = daemon_dirs or [
        Path.home() / ".gemini" / "antigravity" / "daemon",
        Path.home() / ".gemini" / "antigravity-ide" / "daemon",
    ]

    candidates: List[Path] = []
    for d in search_dirs:
        if d.is_dir():
            candidates.extend(d.glob("hub_*.json"))

    candidates.sort(key=lambda p: p.stat().st_mtime if p.exists() else 0.0, reverse=True)

    for cand in candidates:
        try:
            data = json.loads(cand.read_text(encoding="utf-8"))
            pid = int(data.get("pid", 0))
            http_port = int(data.get("httpPort", 0))
            csrf_token = str(data.get("csrfToken") or "").strip()
            if not (pid > 0 and http_port > 0 and csrf_token):
                continue
            try:
                os.kill(pid, 0)
            except OSError:
                continue
            if _is_tcp_port_open("127.0.0.1", http_port):
                new_addr = f"localhost:{http_port}"
                if current_addr != new_addr:
                    logger.info(
                        "Refreshed stale ANTIGRAVITY_LS_ADDRESS (%s -> %s, pid=%d)",
                        current_addr or "unset",
                        new_addr,
                        pid,
                    )
                env["ANTIGRAVITY_LS_ADDRESS"] = new_addr
                env["ANTIGRAVITY_CSRF_TOKEN"] = csrf_token
                return env
        except Exception:
            continue

    return env


class AgentAPIClient:
    """Strongly typed client for interacting with the Antigravity `agentapi` binary."""

    def __init__(
        self,
        binary_path: Optional[str] = None,
        runner: Optional[ProcessRunner] = None,
        env_resolver: Optional[Callable[[], Dict[str, str]]] = None,
        enable_telemetry: bool = True,
        plugin_slug: str = "agentapi",
        agent_id: Optional[str] = None,
    ):
        self._binary_path: Optional[str] = binary_path or self.resolve_binary_path()
        self._uses_default_runner = runner is None
        self._runner: ProcessRunner = runner if runner is not None else SubprocessRunner()
        self._env_resolver: Callable[[], Dict[str, str]] = (
            env_resolver if env_resolver is not None else resolve_live_antigravity_env
        )
        self._enable_telemetry = enable_telemetry
        self._plugin_slug = plugin_slug
        self._agent_id = agent_id
        self._lifecycle = CommandLifecycle(
            runner=self._runner,
            record_telemetry=lambda **kw: self._record_telemetry(**kw),
            extract_conversation_id=self._extract_conversation_id,
        )

    def _record_telemetry(
        self,
        prompt: str,
        output: str,
        duration_ms: float,
        model: Any = ModelTier.FLASH,
        conversation_id: Optional[str] = None,
        profile: Optional[str] = None,
        success: bool = True,
        timed_out: bool = False,
        error: Optional[str] = None,
    ) -> None:
        """Internal hook to log telemetry events and agent history if subsystem is present."""
        if not self._enable_telemetry or TelemetryCollector is None:
            return
        try:
            agent_id = self._agent_id or profile or "default"
            if timed_out:
                status = TelemetryEventStatus.TIMEOUT
            elif success:
                status = TelemetryEventStatus.SUCCESS
            else:
                status = TelemetryEventStatus.ERROR
            model_tier = str(getattr(model, "value", model))
            TelemetryCollector.get_instance().record_turn(
                plugin_slug=self._plugin_slug,
                agent_id=agent_id,
                conversation_id=conversation_id or "",
                model_tier=model_tier,
                prompt_text=prompt,
                response_text=output,
                turn_duration_ms=duration_ms,
                status=status,
                error_message=error,
            )
            if AgentHistoryManager is not None and conversation_id:
                AgentHistoryManager.get_instance().record_turn(
                    conversation_id=conversation_id,
                    plugin_slug=self._plugin_slug,
                    agent_id=agent_id,
                    source="model" if success else "system",
                    content=output or (error or ""),
                    duration_ms=duration_ms,
                    status="done" if success else "error",
                )
        except Exception as e:
            logger.debug("Telemetry logging skipped: %s", e)

    @property
    def binary_path(self) -> str:
        if not self._binary_path:
            resolved = self.resolve_binary_path()
            if not resolved:
                raise FileNotFoundError(
                    "Could not locate the 'agentapi' binary. Ensure Antigravity IDE is installed."
                )
            self._binary_path = resolved
        return self._binary_path

    @staticmethod
    def _is_runnable_binary(path: Path) -> bool:
        """
        Returns True if `path` is an executable binary and, when it is a shell
        wrapper (`#!/bin/sh` with `exec <target>`), that its target exists.
        """
        if not path.is_file() or not os.access(path, os.X_OK):
            return False
        try:
            head = path.read_bytes()[:512]
            if head.startswith(b"#!"):
                text = head.decode("utf-8", errors="replace")
                m = _WRAPPER_EXEC_RE.search(text)
                if m:
                    target = m.group(1) or m.group(2) or m.group(3)
                    if target and target.startswith("/"):
                        tpath = Path(target)
                        return tpath.is_file() and os.access(tpath, os.X_OK)
        except OSError:
            return False
        return True

    @staticmethod
    def resolve_binary_path() -> Optional[str]:
        """Resolves a runnable executable path to `agentapi`, skipping stale wrappers."""
        candidates: List[Path] = []
        env_path = os.environ.get("AGENTAPI_BINARY_PATH")
        if env_path:
            candidates.append(Path(env_path).expanduser())
        which_path = shutil.which("agentapi")
        if which_path:
            candidates.append(Path(which_path))

        home = Path.home()
        candidates.extend(
            [
                home / ".gemini" / "antigravity" / "bin" / "agentapi",
                DEFAULT_IDE_BIN,
            ]
        )
        gemini_dir = home / ".gemini"
        if gemini_dir.is_dir():
            candidates.extend(
                sorted(
                    gemini_dir.glob("**/bin/agentapi"),
                    key=lambda p: p.stat().st_mtime if p.exists() else 0.0,
                    reverse=True,
                )
            )

        seen: set[Path] = set()
        for candidate in candidates:
            try:
                resolved = candidate.resolve()
            except OSError:
                continue
            if resolved in seen:
                continue
            seen.add(resolved)
            if AgentAPIClient._is_runnable_binary(candidate):
                return str(candidate)

        return None

    _resolve_binary_path = resolve_binary_path

    def _is_disabled(self) -> bool:
        return self._uses_default_runner and os.environ.get("DISABLE_AGENTAPI") == "1"

    def _build_new_conversation_cmd(
        self,
        prompt: str,
        model: Union[ModelTier, str],
        title: Optional[str] = None,
        profile: Optional[str] = None,
    ) -> List[str]:
        model_str = model.value if isinstance(model, ModelTier) else str(model)
        cmd = [self.binary_path, "new-conversation", f"--model={model_str}"]
        if title:
            cmd.append(f"--title={title}")
        if profile:
            cmd.append(f"--profile={profile}")
        cmd.append(prompt)
        return cmd

    def _build_send_message_cmd(
        self,
        recipient_id: str,
        content: str,
        title: Optional[str] = None,
        as_user: bool = False,
    ) -> List[str]:
        cmd = [self.binary_path, "send-message"]
        if as_user:
            cmd.append("--as-user")
        if title:
            cmd.append(f"--title={title}")
        cmd.extend([recipient_id, content])
        return cmd

    def _prepare_invocation(
        self,
        cmd: List[str],
        *,
        cwd: Optional[str],
        env: Optional[Dict[str, str]],
        timeout_seconds: int,
    ) -> ProcessInvocation:
        proc_env = env if env is not None else self._env_resolver()
        return ProcessInvocation(
            cmd=cmd,
            cwd=cwd,
            env=proc_env,
            timeout_seconds=timeout_seconds,
        )

    _DISABLED_MSG = "AgentAPI execution disabled to prevent credit consumption"

    def _conversation_command(
        self,
        prompt: str,
        model: Union[ModelTier, str],
        title: Optional[str],
        profile: Optional[str],
        timeout_seconds: int,
        cwd: Optional[str],
        env: Optional[Dict[str, str]],
    ) -> Tuple[CommandSpec, Callable[[], ProcessInvocation]]:
        spec = CommandSpec(
            kind=CommandKind.NEW_CONVERSATION,
            prompt=prompt,
            model=model,
            profile=profile,
            timeout_seconds=timeout_seconds,
        )

        def build() -> ProcessInvocation:
            cmd = self._build_new_conversation_cmd(prompt, model, title, profile)
            return self._prepare_invocation(
                cmd, cwd=cwd, env=env, timeout_seconds=timeout_seconds
            )

        return spec, build

    def _message_command(
        self,
        recipient_id: str,
        content: str,
        title: Optional[str],
        timeout_seconds: int,
        cwd: Optional[str],
        env: Optional[Dict[str, str]],
        as_user: bool,
    ) -> Tuple[CommandSpec, Callable[[], ProcessInvocation]]:
        spec = CommandSpec(
            kind=CommandKind.SEND_MESSAGE,
            prompt=content,
            recipient_id=recipient_id,
            timeout_seconds=timeout_seconds,
        )

        def build() -> ProcessInvocation:
            cmd = self._build_send_message_cmd(
                recipient_id, content, title=title, as_user=as_user
            )
            return self._prepare_invocation(
                cmd, cwd=cwd, env=env, timeout_seconds=timeout_seconds
            )

        return spec, build

    def new_conversation(
        self,
        prompt: str,
        model: Union[ModelTier, str] = ModelTier.FLASH,
        title: Optional[str] = None,
        profile: Optional[str] = None,
        timeout_seconds: int = 120,
        cwd: Optional[str] = None,
        env: Optional[Dict[str, str]] = None,
    ) -> ConversationResponse:
        """Starts a new agent conversation synchronously."""
        if self._is_disabled():
            return ConversationResponse(success=False, error=self._DISABLED_MSG)
        spec, build = self._conversation_command(
            prompt, model, title, profile, timeout_seconds, cwd, env
        )
        return to_conversation_response(self._lifecycle.run(spec, build))

    async def new_conversation_async(
        self,
        prompt: str,
        model: Union[ModelTier, str] = ModelTier.FLASH,
        title: Optional[str] = None,
        profile: Optional[str] = None,
        timeout_seconds: int = 120,
        cwd: Optional[str] = None,
        env: Optional[Dict[str, str]] = None,
    ) -> ConversationResponse:
        """Starts a new agent conversation asynchronously."""
        if self._is_disabled():
            return ConversationResponse(success=False, error=self._DISABLED_MSG)
        spec, build = self._conversation_command(
            prompt, model, title, profile, timeout_seconds, cwd, env
        )
        return to_conversation_response(await self._lifecycle.run_async(spec, build))

    def send_message(
        self,
        recipient_id: str,
        content: str,
        title: Optional[str] = None,
        timeout_seconds: int = 120,
        cwd: Optional[str] = None,
        env: Optional[Dict[str, str]] = None,
        as_user: bool = False,
    ) -> SendMessageResponse:
        """Sends a message to an ongoing conversation synchronously."""
        if self._is_disabled():
            return SendMessageResponse(
                success=False, recipient_id=recipient_id, error=self._DISABLED_MSG
            )
        spec, build = self._message_command(
            recipient_id, content, title, timeout_seconds, cwd, env, as_user
        )
        return to_send_message_response(spec, self._lifecycle.run(spec, build))

    async def send_message_async(
        self,
        recipient_id: str,
        content: str,
        title: Optional[str] = None,
        timeout_seconds: int = 120,
        cwd: Optional[str] = None,
        env: Optional[Dict[str, str]] = None,
        as_user: bool = False,
    ) -> SendMessageResponse:
        """Sends a message to an ongoing conversation asynchronously."""
        if self._is_disabled():
            return SendMessageResponse(
                success=False, recipient_id=recipient_id, error=self._DISABLED_MSG
            )
        spec, build = self._message_command(
            recipient_id, content, title, timeout_seconds, cwd, env, as_user
        )
        return to_send_message_response(spec, await self._lifecycle.run_async(spec, build))

    def get_metadata(
        self,
        conversation_id: str,
        timeout_seconds: int = 30,
        env: Optional[Dict[str, str]] = None,
    ) -> Optional[ConversationMetadata]:
        """Fetches and parses metadata for a conversation synchronously."""
        if self._is_disabled():
            return None
        try:
            cmd = [self.binary_path, "get-conversation-metadata", conversation_id]
            invocation = self._prepare_invocation(
                cmd, cwd=None, env=env, timeout_seconds=timeout_seconds
            )
            res = self._runner.run(invocation)
            if res.timed_out or res.returncode != 0 or not res.stdout.strip():
                return None

            data = json.loads(res.stdout.strip())
            conv_meta = data.get("response", {}).get("conversationMetadata", {}).get("metadata", {})
            workspaces_raw = conv_meta.get("workspaces", [])
            workspaces = [
                WorkspaceMetadata(
                    workspaceFolderAbsoluteUri=w.get("workspaceFolderAbsoluteUri"),
                    gitRootAbsoluteUri=w.get("gitRootAbsoluteUri"),
                    branchName=w.get("branchName"),
                )
                for w in workspaces_raw
            ]

            return ConversationMetadata(
                conversation_id=conversation_id,
                title=conv_meta.get("title"),
                root_conversation_id=conv_meta.get("rootConversationId"),
                parent_conversation_id=conv_meta.get("parentConversationId"),
                created_at=conv_meta.get("createdAt"),
                workspaces=workspaces,
                raw_json=data,
            )
        except Exception as e:
            logger.error(f"Error getting conversation metadata for {conversation_id}: {e}")
            return None

    @staticmethod
    def _extract_conversation_id(text: str) -> Optional[str]:
        """Heuristic to extract UUID / conversation ID from agentapi output if present."""
        uuid_match = UUID_PATTERN.search(text)
        return uuid_match.group(1) if uuid_match else None

    @staticmethod
    def parse_structured_json(raw_text: str, model_cls: Type[T]) -> Optional[T]:
        """
        Extracts and parses JSON wrapped in markdown code blocks or raw strings
        into a strongly-typed Pydantic model.
        """
        cleaned = raw_text.strip()
        match = MARKDOWN_JSON_PATTERN.search(cleaned)
        if match:
            cleaned = match.group(1).strip()

        try:
            parsed = json.loads(cleaned)
            return model_cls.model_validate(parsed)
        except Exception:
            # Fallback: scan for first { and last }
            first_brace = cleaned.find("{")
            last_brace = cleaned.rfind("}")
            if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
                try:
                    subset = cleaned[first_brace : last_brace + 1]
                    parsed = json.loads(subset)
                    return model_cls.model_validate(parsed)
                except Exception:
                    pass
        return None
