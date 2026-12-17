#!/usr/bin/env python3
"""
Canonical Python client for the Antigravity AgentAPI and AGY CLIs.
Provides strongly typed sync and async abstractions, automatic binary location discovery,
live language server environment resolution, and structured JSON response parsing.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import logging
import os
import re
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Dict, List, Optional, Tuple, Type, TypeVar, Union

from pydantic import BaseModel

from gravitron_sdk.history import AgentHistoryManager
from gravitron_sdk.models import (
    AgyExecutionResponse,
    AgyUsageResponse,
    ConversationMetadata,
    ConversationResponse,
    ModelTier,
    SendMessageResponse,
    WorkspaceMetadata,
)
from gravitron_sdk.telemetry import TelemetryCollector, TelemetryEventStatus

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
    """Strongly typed client for interacting with the Antigravity `agentapi` and `agy` binaries."""

    def __init__(
        self,
        binary_path: Optional[str] = None,
        *,
        command_runner: Optional[Callable[..., Any]] = None,
        agy_binary_path: Optional[str] = None,
    ):
        self._command_runner = command_runner
        self._binary_path: Optional[str] = binary_path or self._resolve_binary_path()
        self._agy_binary_path: Optional[str] = agy_binary_path or self._resolve_agy_binary_path()

    def _record_telemetry(
        self,
        prompt: str,
        output: str,
        duration_ms: float,
        model: Any = ModelTier.FLASH,
        conversation_id: Optional[str] = None,
        profile: Optional[str] = None,
        success: bool = True,
        error: Optional[str] = None,
    ) -> None:
        """Internal hook to log telemetry events and agent history if subsystem is present."""
        if TelemetryCollector is None:
            return
        try:
            agent_id = profile or "default"
            status = TelemetryEventStatus.SUCCESS if success else TelemetryEventStatus.ERROR
            model_tier = str(getattr(model, "value", model))
            TelemetryCollector.get_instance().record_turn(
                plugin_slug="agentapi",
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
                    plugin_slug="agentapi",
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
            resolved = self._resolve_binary_path()
            if not resolved:
                raise FileNotFoundError(
                    "Could not locate the 'agentapi' binary. Ensure Antigravity IDE is installed."
                )
            self._binary_path = resolved
        return self._binary_path

    @property
    def agy_binary_path(self) -> str:
        if not self._agy_binary_path:
            resolved = self._resolve_agy_binary_path()
            if not resolved:
                raise FileNotFoundError(
                    "Could not locate the 'agy' CLI binary. Ensure Antigravity CLI is installed in ~/.gemini/bin/agy or $PATH."
                )
            self._agy_binary_path = resolved
        return self._agy_binary_path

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
    def _find_runnable_binary(candidates: List[Path]) -> Optional[str]:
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

    @staticmethod
    def _resolve_binary_path() -> Optional[str]:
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
        return AgentAPIClient._find_runnable_binary(candidates)

    @staticmethod
    def _resolve_agy_binary_path() -> Optional[str]:
        """Resolves a runnable executable path to `agy`, skipping stale wrappers."""
        env_override = os.environ.get("AGY_BINARY_PATH")
        candidates: List[Path] = []
        if env_override:
            candidates.append(Path(env_override).expanduser())

        home = Path.home()
        candidates.extend(
            [
                home / ".gemini" / "bin" / "agy",
                home / ".local" / "bin" / "agy",
                home / ".gemini" / "antigravity-cli" / "bin" / "agy",
            ]
        )

        which_path = shutil.which("agy")
        if which_path:
            candidates.append(Path(which_path))
        return AgentAPIClient._find_runnable_binary(candidates)

    resolve_live_antigravity_env = staticmethod(resolve_live_antigravity_env)

    def _is_subprocess_blocked_in_tests(
        self,
        *,
        is_async: bool = False,
        include_disable_agy: bool = False,
    ) -> bool:
        """Prevents accidental live quota consumption during automated pytest execution."""
        if self._command_runner is not None:
            return False
        blocked_env = os.environ.get("DISABLE_AGENTAPI") == "1" or (
            include_disable_agy and os.environ.get("DISABLE_AGY") == "1"
        )
        if blocked_env or "pytest" in sys.modules or os.environ.get("PYTEST_CURRENT_TEST"):
            from unittest.mock import AsyncMock, Mock

            if is_async:
                return not isinstance(asyncio.create_subprocess_exec, (Mock, AsyncMock))
            return not isinstance(subprocess.run, Mock)
        return False

    def _invoke_runner(
        self,
        cmd: List[str],
        *,
        cwd: Optional[str] = None,
        timeout_seconds: int = 120,
        env: Optional[Dict[str, str]] = None,
    ) -> Tuple[int, str, str]:
        """Executes `cmd` through an injected command_runner or `subprocess.run`."""
        if self._command_runner is not None:
            runner = self._command_runner
            try:
                sig = inspect.signature(runner)
                params = sig.parameters
                accepts_kwargs = any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
                )
            except (TypeError, ValueError):
                params = {}
                accepts_kwargs = False

            if accepts_kwargs or "capture_output" in params:
                kwargs: Dict[str, Any] = {
                    "capture_output": True,
                    "text": True,
                    "timeout": timeout_seconds,
                }
                if cwd is not None and (accepts_kwargs or "cwd" in params):
                    kwargs["cwd"] = cwd
                if env is not None and (accepts_kwargs or "env" in params):
                    kwargs["env"] = env
                res = runner(cmd, **kwargs)
            else:
                res = runner(cmd, cwd, timeout_seconds)

            rc = int(getattr(res, "returncode", 0))
            stdout = getattr(res, "stdout", "") or ""
            stderr = getattr(res, "stderr", "") or ""
            return rc, stdout, stderr

        proc_env = env if env is not None else resolve_live_antigravity_env()
        res = subprocess.run(
            cmd,
            cwd=cwd,
            env=proc_env,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
        return res.returncode, (res.stdout or ""), (res.stderr or "")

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
        if self._is_subprocess_blocked_in_tests(is_async=False):
            return ConversationResponse(
                success=False,
                error="AgentAPI execution disabled to prevent credit consumption",
            )

        t0 = time.time()
        try:
            cmd = self._build_new_conversation_cmd(prompt, model, title, profile)
            rc, stdout, stderr = self._invoke_runner(
                cmd,
                cwd=cwd,
                timeout_seconds=timeout_seconds,
                env=env,
            )
            dur_ms = (time.time() - t0) * 1000
            raw = stdout.strip()
            err = stderr.strip()

            if rc == 0:
                cid = self._extract_conversation_id(raw)
                self._record_telemetry(
                    prompt=prompt,
                    output=raw,
                    duration_ms=dur_ms,
                    model=model,
                    conversation_id=cid,
                    profile=profile,
                    success=True,
                )
                return ConversationResponse(
                    success=True,
                    conversation_id=cid,
                    output=raw,
                    raw_output=raw,
                )
            self._record_telemetry(
                prompt=prompt,
                output=raw,
                duration_ms=dur_ms,
                model=model,
                profile=profile,
                success=False,
                error=err or raw,
            )
            return ConversationResponse(
                success=False,
                error=err or raw or f"Process exited with code {rc}",
                raw_output=raw,
            )
        except subprocess.TimeoutExpired:
            dur_ms = (time.time() - t0) * 1000
            self._record_telemetry(
                prompt=prompt,
                output="",
                duration_ms=dur_ms,
                model=model,
                profile=profile,
                success=False,
                error=f"agentapi new-conversation timed out after {timeout_seconds}s",
            )
            return ConversationResponse(
                success=False,
                error=f"agentapi new-conversation timed out after {timeout_seconds}s",
            )
        except Exception as e:
            dur_ms = (time.time() - t0) * 1000
            self._record_telemetry(
                prompt=prompt,
                output="",
                duration_ms=dur_ms,
                model=model,
                profile=profile,
                success=False,
                error=str(e),
            )
            return ConversationResponse(
                success=False,
                error=str(e),
            )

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
        if self._command_runner is not None:
            return await asyncio.to_thread(
                self.new_conversation,
                prompt,
                model,
                title,
                profile,
                timeout_seconds,
                cwd,
                env,
            )
        if self._is_subprocess_blocked_in_tests(is_async=True):
            return ConversationResponse(
                success=False,
                error="AgentAPI execution disabled to prevent credit consumption",
            )

        t0 = time.time()
        try:
            cmd = self._build_new_conversation_cmd(prompt, model, title, profile)
            proc_env = env if env is not None else resolve_live_antigravity_env()
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                cwd=cwd,
                env=proc_env,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await asyncio.wait_for(
                proc.communicate(),
                timeout=timeout_seconds,
            )
            dur_ms = (time.time() - t0) * 1000
            raw = stdout.decode("utf-8", errors="replace").strip()
            err = stderr.decode("utf-8", errors="replace").strip()

            if proc.returncode == 0:
                cid = self._extract_conversation_id(raw)
                self._record_telemetry(
                    prompt=prompt,
                    output=raw,
                    duration_ms=dur_ms,
                    model=model,
                    conversation_id=cid,
                    profile=profile,
                    success=True,
                )
                return ConversationResponse(
                    success=True,
                    conversation_id=cid,
                    output=raw,
                    raw_output=raw,
                )
            self._record_telemetry(
                prompt=prompt,
                output=raw,
                duration_ms=dur_ms,
                model=model,
                profile=profile,
                success=False,
                error=err or raw,
            )
            return ConversationResponse(
                success=False,
                error=err or raw or f"Process exited with code {proc.returncode}",
                raw_output=raw,
            )
        except asyncio.TimeoutError:
            dur_ms = (time.time() - t0) * 1000
            self._record_telemetry(
                prompt=prompt,
                output="",
                duration_ms=dur_ms,
                model=model,
                profile=profile,
                success=False,
                error=f"agentapi new-conversation timed out after {timeout_seconds}s",
            )
            return ConversationResponse(
                success=False,
                error=f"agentapi new-conversation timed out after {timeout_seconds}s",
            )
        except Exception as e:
            dur_ms = (time.time() - t0) * 1000
            self._record_telemetry(
                prompt=prompt,
                output="",
                duration_ms=dur_ms,
                model=model,
                profile=profile,
                success=False,
                error=str(e),
            )
            return ConversationResponse(
                success=False,
                error=str(e),
            )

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
        if self._is_subprocess_blocked_in_tests(is_async=False):
            return SendMessageResponse(
                success=False,
                recipient_id=recipient_id,
                error="AgentAPI execution disabled to prevent credit consumption",
            )

        t0 = time.time()
        try:
            cmd = self._build_send_message_cmd(
                recipient_id, content, title=title, as_user=as_user
            )
            rc, stdout, stderr = self._invoke_runner(
                cmd,
                cwd=cwd,
                timeout_seconds=timeout_seconds,
                env=env,
            )
            dur_ms = (time.time() - t0) * 1000
            raw = stdout.strip()
            err = stderr.strip()

            if rc == 0:
                self._record_telemetry(
                    prompt=content,
                    output=raw,
                    duration_ms=dur_ms,
                    conversation_id=recipient_id,
                    success=True,
                )
                return SendMessageResponse(
                    success=True,
                    recipient_id=recipient_id,
                    output=raw,
                )
            self._record_telemetry(
                prompt=content,
                output=raw,
                duration_ms=dur_ms,
                conversation_id=recipient_id,
                success=False,
                error=err or raw,
            )
            return SendMessageResponse(
                success=False,
                recipient_id=recipient_id,
                error=err or raw or f"Process exited with code {rc}",
            )
        except subprocess.TimeoutExpired:
            dur_ms = (time.time() - t0) * 1000
            self._record_telemetry(
                prompt=content,
                output="",
                duration_ms=dur_ms,
                conversation_id=recipient_id,
                success=False,
                error=f"agentapi send-message timed out after {timeout_seconds}s",
            )
            return SendMessageResponse(
                success=False,
                recipient_id=recipient_id,
                error=f"agentapi send-message timed out after {timeout_seconds}s",
            )
        except Exception as e:
            dur_ms = (time.time() - t0) * 1000
            self._record_telemetry(
                prompt=content,
                output="",
                duration_ms=dur_ms,
                conversation_id=recipient_id,
                success=False,
                error=str(e),
            )
            return SendMessageResponse(
                success=False,
                recipient_id=recipient_id,
                error=str(e),
            )

    def get_metadata(
        self,
        conversation_id: str,
        timeout_seconds: int = 30,
        env: Optional[Dict[str, str]] = None,
    ) -> Optional[ConversationMetadata]:
        """Fetches and parses metadata for a conversation synchronously."""
        if self._is_subprocess_blocked_in_tests(is_async=False):
            return None
        try:
            cmd = [self.binary_path, "get-conversation-metadata", conversation_id]
            rc, stdout, _ = self._invoke_runner(
                cmd,
                timeout_seconds=timeout_seconds,
                env=env,
            )
            if rc != 0 or not stdout.strip():
                return None

            data = json.loads(stdout.strip())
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

    # ------------------------------------------------------------------
    # AGY CLI execution methods
    # ------------------------------------------------------------------

    @staticmethod
    def _build_agy_env(env: Optional[Dict[str, str]] = None) -> Dict[str, str]:
        merged = dict(env if env is not None else os.environ)
        merged.setdefault("NO_COLOR", "1")
        merged.setdefault("TERM", "dumb")
        return merged

    def run_agy_command(
        self,
        args: List[str],
        *,
        cwd: Optional[str] = None,
        timeout_seconds: int = 30,
        env: Optional[Dict[str, str]] = None,
    ) -> AgyExecutionResponse:
        """Executes an arbitrary `agy` CLI subcommand through the SDK."""
        if self._is_subprocess_blocked_in_tests(is_async=False, include_disable_agy=True):
            return AgyExecutionResponse(
                success=False,
                returncode=1,
                error="Live agy execution is disabled in test environment to prevent quota consumption.",
            )

        t0 = time.time()
        try:
            cmd = [self.agy_binary_path, *args]
            rc, stdout, stderr = self._invoke_runner(
                cmd,
                cwd=cwd,
                timeout_seconds=timeout_seconds,
                env=self._build_agy_env(env),
            )
            dur_ms = (time.time() - t0) * 1000.0
            if rc == 0:
                return AgyExecutionResponse(
                    success=True,
                    output=stdout,
                    stderr=stderr,
                    returncode=rc,
                    duration_ms=dur_ms,
                )
            return AgyExecutionResponse(
                success=False,
                output=stdout,
                stderr=stderr,
                error=stderr.strip() or stdout.strip() or f"agy exited with status code {rc}",
                returncode=rc,
                duration_ms=dur_ms,
            )
        except subprocess.TimeoutExpired:
            return AgyExecutionResponse(
                success=False,
                returncode=124,
                error=f"agy command timed out after {timeout_seconds}s",
                duration_ms=(time.time() - t0) * 1000.0,
            )
        except FileNotFoundError as exc:
            return AgyExecutionResponse(
                success=False,
                returncode=127,
                error=str(exc),
                duration_ms=(time.time() - t0) * 1000.0,
            )
        except Exception as exc:
            return AgyExecutionResponse(
                success=False,
                returncode=1,
                error=str(exc),
                duration_ms=(time.time() - t0) * 1000.0,
            )

    def get_agy_usage(
        self,
        *,
        timeout_seconds: int = 10,
        env: Optional[Dict[str, str]] = None,
    ) -> AgyUsageResponse:
        """Executes `agy usage --json` and parses the JSON quota response."""
        res = self.run_agy_command(
            ["usage", "--json"],
            timeout_seconds=timeout_seconds,
            env=env,
        )
        if not res.success:
            return AgyUsageResponse(
                success=False,
                error=res.error or f"agy usage --json returned rc={res.returncode}",
                returncode=res.returncode,
            )
        if not res.output.strip():
            return AgyUsageResponse(
                success=False,
                error="agy usage --json returned empty output",
                returncode=res.returncode,
            )
        try:
            payload = json.loads(res.output)
        except Exception as exc:
            return AgyUsageResponse(
                success=False,
                error=f"Failed to parse agy usage JSON: {exc}",
                returncode=res.returncode,
            )
        if not isinstance(payload, dict):
            return AgyUsageResponse(
                success=False,
                error="Unexpected non-object payload from agy usage --json",
                returncode=res.returncode,
            )
        status = str(payload.get("status") or "")
        groups = (payload.get("command") or {}).get("data", {}).get("groups", [])
        if status != "SUCCESS" or not isinstance(groups, list) or not groups:
            return AgyUsageResponse(
                success=False,
                status=status,
                groups=groups if isinstance(groups, list) else [],
                raw_json=payload,
                error=f"agy usage status={status!r} returned {len(groups) if isinstance(groups, list) else 0} groups",
                returncode=res.returncode,
            )
        return AgyUsageResponse(
            success=True,
            status=status,
            groups=groups,
            raw_json=payload,
            returncode=res.returncode,
        )

    def list_agy_models_raw(
        self,
        *,
        timeout_seconds: int = 15,
        env: Optional[Dict[str, str]] = None,
    ) -> AgyExecutionResponse:
        """Executes `agy models` and returns the raw output."""
        return self.run_agy_command(
            ["models"],
            timeout_seconds=timeout_seconds,
            env=env,
        )

    def build_agy_print_command(
        self,
        prompt: str,
        *,
        model: str = "gemini-3.8-flash-medium",
        output_format: Optional[str] = "text",
        disable_slash_commands: bool = True,
        dangerously_skip_permissions: bool = False,
        effort: Optional[str] = None,
        json_schema: Optional[str] = None,
        use_flag_prompt: bool = False,
    ) -> List[str]:
        """Builds an `agy` stateless prompt execution command vector."""
        cmd: List[str] = [self.agy_binary_path]
        if disable_slash_commands:
            cmd.append("--disable-slash-commands")
        if dangerously_skip_permissions:
            cmd.append("--dangerously-skip-permissions")
        if output_format:
            cmd.extend(["--output-format", output_format])
        cmd.extend(["--model", model])
        if effort:
            cmd.extend(["--effort", effort])
        if json_schema:
            cmd.extend(["--json-schema", json_schema])
        if use_flag_prompt:
            cmd.extend(["-p", prompt])
        else:
            cmd.append(f"--print={prompt}")
        return cmd

    def run_agy_print(
        self,
        prompt: str,
        *,
        model: str = "gemini-3.8-flash-medium",
        timeout_seconds: int = 180,
        output_format: Optional[str] = "text",
        disable_slash_commands: bool = True,
        dangerously_skip_permissions: bool = False,
        effort: Optional[str] = None,
        json_schema: Optional[str] = None,
        use_flag_prompt: bool = False,
        cwd: Optional[str] = None,
        env: Optional[Dict[str, str]] = None,
    ) -> AgyExecutionResponse:
        """Executes a synchronous `agy` stateless prompt invocation."""
        if self._is_subprocess_blocked_in_tests(is_async=False, include_disable_agy=True):
            return AgyExecutionResponse(
                success=False,
                returncode=1,
                error="Live agy execution is disabled in test environment to prevent quota consumption.",
            )

        t0 = time.time()
        try:
            cmd = self.build_agy_print_command(
                prompt,
                model=model,
                output_format=output_format,
                disable_slash_commands=disable_slash_commands,
                dangerously_skip_permissions=dangerously_skip_permissions,
                effort=effort,
                json_schema=json_schema,
                use_flag_prompt=use_flag_prompt,
            )
            rc, stdout, stderr = self._invoke_runner(
                cmd,
                cwd=cwd,
                timeout_seconds=timeout_seconds,
                env=self._build_agy_env(env),
            )
            dur_ms = (time.time() - t0) * 1000.0
            if rc == 0:
                return AgyExecutionResponse(
                    success=True,
                    output=stdout,
                    stderr=stderr,
                    returncode=rc,
                    duration_ms=dur_ms,
                )
            return AgyExecutionResponse(
                success=False,
                output=stdout,
                stderr=stderr,
                error=stderr.strip() or stdout.strip() or f"agy exited with status code {rc}",
                returncode=rc,
                duration_ms=dur_ms,
            )
        except subprocess.TimeoutExpired:
            return AgyExecutionResponse(
                success=False,
                returncode=124,
                error=f"agy completion timed out after {timeout_seconds}s",
                duration_ms=(time.time() - t0) * 1000.0,
            )
        except Exception as exc:
            return AgyExecutionResponse(
                success=False,
                returncode=1,
                error=str(exc),
                duration_ms=(time.time() - t0) * 1000.0,
            )

    async def run_agy_print_async(
        self,
        prompt: str,
        *,
        model: str = "gemini-3.8-flash-medium",
        timeout_seconds: int = 180,
        output_format: Optional[str] = "text",
        disable_slash_commands: bool = True,
        dangerously_skip_permissions: bool = False,
        effort: Optional[str] = None,
        json_schema: Optional[str] = None,
        use_flag_prompt: bool = False,
        cwd: Optional[str] = None,
        env: Optional[Dict[str, str]] = None,
    ) -> AgyExecutionResponse:
        """Executes an asynchronous `agy` stateless prompt invocation."""
        if self._command_runner is not None:
            return await asyncio.to_thread(
                self.run_agy_print,
                prompt,
                model=model,
                timeout_seconds=timeout_seconds,
                output_format=output_format,
                disable_slash_commands=disable_slash_commands,
                dangerously_skip_permissions=dangerously_skip_permissions,
                effort=effort,
                json_schema=json_schema,
                use_flag_prompt=use_flag_prompt,
                cwd=cwd,
                env=env,
            )
        if self._is_subprocess_blocked_in_tests(is_async=True, include_disable_agy=True):
            return AgyExecutionResponse(
                success=False,
                returncode=1,
                error="Live agy execution is disabled in test environment to prevent quota consumption.",
            )

        t0 = time.time()
        proc: Optional[asyncio.subprocess.Process] = None
        try:
            cmd = self.build_agy_print_command(
                prompt,
                model=model,
                output_format=output_format,
                disable_slash_commands=disable_slash_commands,
                dangerously_skip_permissions=dangerously_skip_permissions,
                effort=effort,
                json_schema=json_schema,
                use_flag_prompt=use_flag_prompt,
            )
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                cwd=cwd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=self._build_agy_env(env),
            )
            stdout_bytes, stderr_bytes = await asyncio.wait_for(
                proc.communicate(),
                timeout=timeout_seconds,
            )
            dur_ms = (time.time() - t0) * 1000.0
            stdout_str = stdout_bytes.decode("utf-8", errors="replace")
            stderr_str = stderr_bytes.decode("utf-8", errors="replace")
            rc = proc.returncode if proc.returncode is not None else 1
            if rc == 0:
                return AgyExecutionResponse(
                    success=True,
                    output=stdout_str,
                    stderr=stderr_str,
                    returncode=rc,
                    duration_ms=dur_ms,
                )
            return AgyExecutionResponse(
                success=False,
                output=stdout_str,
                stderr=stderr_str,
                error=stderr_str.strip() or stdout_str.strip() or f"agy exited with status code {rc}",
                returncode=rc,
                duration_ms=dur_ms,
            )
        except asyncio.TimeoutError:
            if proc and proc.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
                    await proc.wait()
            return AgyExecutionResponse(
                success=False,
                returncode=124,
                error=f"agy completion timed out after {timeout_seconds}s",
                duration_ms=(time.time() - t0) * 1000.0,
            )
        except Exception as exc:
            if proc and proc.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
                    await proc.wait()
            return AgyExecutionResponse(
                success=False,
                returncode=1,
                error=str(exc),
                duration_ms=(time.time() - t0) * 1000.0,
            )

    async def stream_agy_print(
        self,
        prompt: str,
        *,
        model: str = "gemini-3.8-flash-medium",
        timeout_seconds: int = 180,
        output_format: Optional[str] = "text",
        disable_slash_commands: bool = True,
        dangerously_skip_permissions: bool = False,
        effort: Optional[str] = None,
        json_schema: Optional[str] = None,
        use_flag_prompt: bool = False,
        cwd: Optional[str] = None,
        env: Optional[Dict[str, str]] = None,
    ) -> AsyncIterator[str]:
        """Streams stdout text chunks from `agy` asynchronously."""
        if self._command_runner is not None:
            res = await self.run_agy_print_async(
                prompt,
                model=model,
                timeout_seconds=timeout_seconds,
                output_format=output_format,
                disable_slash_commands=disable_slash_commands,
                dangerously_skip_permissions=dangerously_skip_permissions,
                effort=effort,
                json_schema=json_schema,
                use_flag_prompt=use_flag_prompt,
                cwd=cwd,
                env=env,
            )
            if not res.success:
                raise RuntimeError(res.error or "agy execution failed")
            if res.output:
                yield res.output
            return

        if self._is_subprocess_blocked_in_tests(is_async=True, include_disable_agy=True):
            raise RuntimeError(
                "Live agy execution is disabled in test environment to prevent quota consumption."
            )

        cmd = self.build_agy_print_command(
            prompt,
            model=model,
            output_format=output_format,
            disable_slash_commands=disable_slash_commands,
            dangerously_skip_permissions=dangerously_skip_permissions,
            effort=effort,
            json_schema=json_schema,
            use_flag_prompt=use_flag_prompt,
        )
        proc: Optional[asyncio.subprocess.Process] = None
        stderr_task: Optional[asyncio.Task[bytes]] = None
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                cwd=cwd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=self._build_agy_env(env),
            )

            async def _drain_stderr() -> bytes:
                if proc and proc.stderr:
                    return await proc.stderr.read()
                return b""

            stderr_task = asyncio.create_task(_drain_stderr())

            if proc.stdout:
                while True:
                    chunk_bytes = await asyncio.wait_for(
                        proc.stdout.read(1024),
                        timeout=timeout_seconds,
                    )
                    if not chunk_bytes:
                        break
                    yield chunk_bytes.decode("utf-8", errors="replace")

            rc = await asyncio.wait_for(proc.wait(), timeout=10)
            stderr_bytes = await stderr_task if stderr_task else b""
            if rc != 0:
                err_txt = stderr_bytes.decode("utf-8", errors="replace").strip()
                raise RuntimeError(err_txt or f"agy exited with status code {rc}")
        except asyncio.TimeoutError as exc:
            raise RuntimeError(f"agy stream timed out after {timeout_seconds}s") from exc
        finally:
            if stderr_task and not stderr_task.done():
                stderr_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await stderr_task
            if proc and proc.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
                    await proc.wait()

    def open_in_agy(
        self,
        target: Path,
        *,
        line: Optional[int] = None,
        popen: Optional[Callable[..., Any]] = None,
    ) -> bool:
        """Opens a local file or directory in Antigravity IDE (`agy`)."""
        try:
            exe = self.agy_binary_path
        except FileNotFoundError:
            return False
        target_arg = f"{target}:{line}" if line and target.is_file() else str(target)
        cmd = [exe, "--goto", target_arg] if line and target.is_file() else [exe, str(target)]
        launcher = popen or subprocess.Popen
        launcher(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        return True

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
