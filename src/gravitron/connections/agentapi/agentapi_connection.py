#!/usr/bin/env python3
"""
AgentAPI Connection Strategy and Connection for Google Antigravity SDK.
Implements the abstract ConnectionStrategy and Connection interfaces,
enabling native Antigravity model quota usage via local agentapi CLI.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
import contextlib
import logging
from pathlib import Path
import time
from typing import Any, Optional, Sequence

from google.antigravity import types
from google.antigravity.connections import connection
from gravitron.client import AgentAPIClient
from gravitron.connections.agentapi.transcript_streamer import TranscriptStreamer
from gravitron.process_runner import ProcessRunner

logger = logging.getLogger("Gravitron.AgentAPIConnection")


def _extract_text_from_content(prompt: types.Content | None) -> str:
    """Extracts a flat string from a string, list of strings, or Content object."""
    if prompt is None:
        return ""
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, (list, tuple, Sequence)):
        parts = []
        for p in prompt:
            if isinstance(p, str):
                parts.append(p)
            elif hasattr(p, "text") and getattr(p, "text"):
                parts.append(str(p.text))
            elif hasattr(p, "content") and getattr(p, "content"):
                parts.append(str(p.content))
            else:
                parts.append(str(p))
        return " ".join(parts)
    if hasattr(prompt, "text") and getattr(prompt, "text"):
        return str(prompt.text)
    return str(prompt)


class AgentAPIConnection(connection.Connection):
    """Active connection session with the local Antigravity agentapi CLI."""

    def __init__(
        self,
        binary_path: str,
        app_data_dir: Path,
        model_tier: str = "flash",
        title: Optional[str] = None,
        profile: Optional[str] = None,
        timeout_seconds: int = 120,
        conversation_id: Optional[str] = None,
        debug_config: Optional[connection.DebugConfig] = None,
        plugin_slug: str = "default",
        agent_id: str = "default",
        workspace: Optional[str] = None,
        enable_telemetry: bool = True,
        client: Optional[AgentAPIClient] = None,
        runner: Optional[ProcessRunner] = None,
    ):
        self._enable_telemetry = enable_telemetry
        self._binary_path = binary_path
        self._app_data_dir = app_data_dir
        self._model_tier = model_tier
        self._title = title
        self._profile = profile
        self._timeout_seconds = timeout_seconds
        self._conversation_id = conversation_id or ""
        self._debug_config = debug_config
        self._plugin_slug = plugin_slug
        self._agent_id = agent_id
        self._workspace = workspace
        self._client = client if client is not None else AgentAPIClient(
            binary_path=binary_path,
            runner=runner,
            enable_telemetry=enable_telemetry,
            plugin_slug=plugin_slug,
            agent_id=agent_id,
        )

        self._is_idle = True
        self._active_task: Optional[asyncio.Task[None]] = None
        self._turn_stop_event = asyncio.Event()
        self._streamer: Optional[TranscriptStreamer] = None
        self._last_stop_reason = types.StopReason.UNSPECIFIED
        self._turn_start_time = 0.0
        self._last_prompt_text = ""

    @property
    def is_idle(self) -> bool:
        return self._is_idle

    @property
    def conversation_id(self) -> str:
        return self._conversation_id

    @property
    def debug_config(self) -> Optional[connection.DebugConfig]:
        return self._debug_config

    @property
    def _last_turn_stop_reason(self) -> types.StopReason:
        return self._last_stop_reason

    def _resolve_cwd(self) -> Optional[str]:
        if not self._workspace:
            return None
        ws_path = Path(self._workspace).resolve()
        if ws_path.exists() and ws_path.is_dir():
            return str(ws_path)
        return None

    async def send(self, prompt: types.Content | None, **kwargs: Any) -> None:
        """Sends a prompt or instruction to the agent session."""
        prompt_text = _extract_text_from_content(prompt)
        if not prompt_text.strip():
            raise ValueError("Cannot send empty prompt content.")

        self._is_idle = False
        self._turn_stop_event.clear()
        self._turn_start_time = time.time()
        self._last_prompt_text = prompt_text

        is_new = not bool(self._conversation_id)
        self._active_task = asyncio.create_task(self._run_turn(prompt_text, is_new))

    async def _run_turn(self, prompt_text: str, is_new: bool) -> None:
        """Executes the active turn via AgentAPIClient and signals completion."""
        cwd_dir = self._resolve_cwd()
        try:
            if is_new:
                response = await self._client.new_conversation_async(
                    prompt=prompt_text,
                    model=self._model_tier,
                    title=self._title,
                    profile=self._profile,
                    timeout_seconds=self._timeout_seconds,
                    cwd=cwd_dir,
                )
                if response.conversation_id:
                    self._conversation_id = response.conversation_id
                    logger.info("Captured conversation_id: %s", self._conversation_id)
            else:
                response = await self._client.send_message_async(
                    recipient_id=self._conversation_id,
                    content=prompt_text,
                    title=self._title,
                    timeout_seconds=self._timeout_seconds,
                    cwd=cwd_dir,
                )

            if response.timed_out:
                logger.warning("agentapi turn timed out after %ss", self._timeout_seconds)
                self._last_stop_reason = types.StopReason.MAX_MODEL_CALLS_EXCEEDED
            else:
                if not response.success:
                    logger.error("agentapi turn failed: %s", response.error)
                self._last_stop_reason = types.StopReason.UNSPECIFIED
        except asyncio.CancelledError:
            self._last_stop_reason = types.StopReason.UNSPECIFIED
            raise
        except Exception as e:
            logger.exception("Error running turn: %s", e)
            self._last_stop_reason = types.StopReason.UNSPECIFIED
        finally:
            self._turn_stop_event.set()
            self._is_idle = True
            self._active_task = None

    async def receive_steps(self) -> AsyncIterator[types.Step]:
        """Receives and yields Step objects in real time."""
        # Wait until conversation_id is resolved (either pre-existing or extracted)
        timeout = 10.0
        elapsed = 0.0
        while not self._conversation_id and elapsed < timeout and not self._turn_stop_event.is_set():
            await asyncio.sleep(0.05)
            elapsed += 0.05

        if not self._conversation_id:
            logger.warning("No conversation_id available for transcript streaming")
            return

        self._streamer = TranscriptStreamer(
            conversation_id=self._conversation_id,
            app_data_dir=self._app_data_dir,
        )

        async for step in self._streamer.stream_steps(self._turn_stop_event):
            yield step

    async def send_trigger_notification(self, content: str) -> None:
        """Sends a reactive trigger message into the running agent session."""
        if not self._conversation_id:
            logger.warning("Cannot send trigger notification: no conversation_id active")
            return

        logger.debug("Dispatching trigger notification to conversation %s", self._conversation_id)
        response = await self._client.send_message_async(
            recipient_id=self._conversation_id,
            content=content,
            title=self._title,
            timeout_seconds=self._timeout_seconds,
            cwd=self._resolve_cwd(),
        )
        if not response.success:
            logger.error("Failed to deliver trigger notification: %s", response.error)

    async def wait_for_idle(self) -> None:
        """Blocks until the connection becomes idle."""
        while not self._is_idle:
            await asyncio.sleep(0.05)

    async def disconnect(self) -> None:
        """Disconnects the session: cancels any active turn and releases resources."""
        await self.cancel()
        self._streamer = None

    async def cancel(self) -> None:
        """Cancels the active turn in progress."""
        task = self._active_task
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        self._turn_stop_event.set()
        self._is_idle = True


class AgentAPIConnectionStrategy(connection.ConnectionStrategy):
    """Strategy for establishing a Connection to the local agentapi CLI."""

    def __init__(
        self,
        config: Any,
        tool_runner: Any,
        hook_runner: Any,
        runner: Optional[ProcessRunner] = None,
    ):
        self._config = config
        self._tool_runner = tool_runner
        self._hook_runner = hook_runner
        self._runner = runner
        self._binary_path: Optional[str] = None
        self._connection: Optional[AgentAPIConnection] = None

    @property
    def debug_config(self) -> Optional[connection.DebugConfig]:
        """Returns the debug configuration for this strategy, or None."""
        return getattr(self._config, "debug_config", None)

    def connect(self) -> connection.Connection:
        """Returns the established Connection."""
        if not self._connection:
            raise RuntimeError("AgentAPIConnectionStrategy has not been initialized via __aenter__.")
        return self._connection

    async def __aenter__(self) -> None:
        """Validates the environment and prepares the connection."""
        app_data_dir = Path(getattr(self._config, "app_data_dir", None) or Path.home() / ".gemini" / "antigravity-ide")
        model_tier = str(getattr(self._config.model, "value", self._config.model))
        plugin_slug = getattr(self._config, "plugin_slug", "default")
        agent_id = getattr(self._config, "agent_id", None) or getattr(self._config, "profile", None) or "default"
        enable_telemetry = getattr(self._config, "enable_telemetry", True)

        client = AgentAPIClient(
            binary_path=getattr(self._config, "binary_path", None),
            runner=self._runner,
            enable_telemetry=enable_telemetry,
            plugin_slug=plugin_slug,
            agent_id=agent_id,
        )
        self._binary_path = client.binary_path

        debug_config = self.debug_config
        if debug_config is not None:
            debug_config.apply_logging()

        workspace = None
        if getattr(self._config, "workspaces", None) and len(self._config.workspaces) > 0:
            workspace = self._config.workspaces[0]
        elif getattr(self._config, "active_project", None):
            workspace = self._config.active_project
        elif getattr(self._config, "project_path", None):
            workspace = self._config.project_path
        if workspace:
            workspace = connection.normalize_workspace_path(workspace)

        self._connection = AgentAPIConnection(
            binary_path=self._binary_path,
            app_data_dir=app_data_dir,
            model_tier=model_tier,
            title=getattr(self._config, "title", None),
            profile=getattr(self._config, "profile", None),
            timeout_seconds=getattr(self._config, "timeout_seconds", 120),
            conversation_id=getattr(self._config, "conversation_id", None),
            debug_config=debug_config,
            plugin_slug=plugin_slug,
            agent_id=agent_id,
            workspace=workspace,
            enable_telemetry=enable_telemetry,
            client=client,
        )

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """Tears down the connection and cancels active processes."""
        if self._connection:
            try:
                await self._connection.disconnect()
            finally:
                self._connection = None
