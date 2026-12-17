#!/usr/bin/env python3
"""Tests for AgentAPIClient binary discovery, AgentAPI commands, and AGY CLI routing."""

import json
import os
import socket
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

from gravitron_sdk.client import AgentAPIClient, resolve_live_antigravity_env
from gravitron_sdk.models import ModelTier


def test_is_runnable_binary_skips_stale_wrapper(tmp_path: Path):
    stale = tmp_path / "stale_agentapi"
    stale.write_text('#!/bin/sh\nexec "/nonexistent/path/language_server" agentapi "$@"\n', encoding="utf-8")
    stale.chmod(0o755)
    assert AgentAPIClient._is_runnable_binary(stale) is False

    target = tmp_path / "real_bin"
    target.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    target.chmod(0o755)

    valid = tmp_path / "valid_agentapi"
    valid.write_text(f'#!/bin/sh\nexec "{target}" agentapi "$@"\n', encoding="utf-8")
    valid.chmod(0o755)
    assert AgentAPIClient._is_runnable_binary(valid) is True


def test_resolve_live_antigravity_env_refreshes_stale_port(tmp_path: Path):
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    live_port = srv.getsockname()[1]

    try:
        daemon_dir = tmp_path / "daemon"
        daemon_dir.mkdir(parents=True, exist_ok=True)
        (daemon_dir / f"hub_{live_port}.json").write_text(
            json.dumps(
                {
                    "pid": os.getpid(),
                    "httpPort": live_port,
                    "csrfToken": "fresh-csrf-token",
                }
            ),
            encoding="utf-8",
        )
        refreshed = resolve_live_antigravity_env(
            {
                "ANTIGRAVITY_LS_ADDRESS": "localhost:1",
                "ANTIGRAVITY_CSRF_TOKEN": "stale-token",
                "ANTIGRAVITY_CONVERSATION_ID": "must-be-removed",
            },
            daemon_dirs=[daemon_dir],
        )
        assert refreshed["ANTIGRAVITY_LS_ADDRESS"] == f"localhost:{live_port}"
        assert refreshed["ANTIGRAVITY_CSRF_TOKEN"] == "fresh-csrf-token"
        assert "ANTIGRAVITY_CONVERSATION_ID" not in refreshed
    finally:
        srv.close()


def test_agentapi_client_new_conversation_send_and_metadata_with_runner():
    recorded = []
    cid = "11111111-2222-3333-4444-555555555555"

    def runner(cmd, cwd, timeout):
        recorded.append((list(cmd), cwd, timeout))
        if cmd[1] == "new-conversation":
            return subprocess.CompletedProcess(cmd, 0, stdout=f"Started {cid}\n", stderr="")
        if cmd[1] == "get-conversation-metadata":
            payload = {
                "response": {
                    "conversationMetadata": {
                        "metadata": {
                            "title": "Codebase Architect",
                            "workspaces": [{"workspaceFolderAbsoluteUri": "file:///tmp/repo"}],
                        }
                    }
                }
            }
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload), stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    client = AgentAPIClient(binary_path="/mock/agentapi", command_runner=runner)
    res = client.new_conversation("Hello", model=ModelTier.PRO, title="T", cwd="/tmp/repo", timeout_seconds=30)
    assert res.success is True
    assert res.conversation_id == cid
    assert recorded[0][0] == ["/mock/agentapi", "new-conversation", "--model=pro", "--title=T", "Hello"]
    assert recorded[0][1] == "/tmp/repo"

    msg = client.send_message(cid, "Next", title="Step", as_user=True, cwd="/tmp/repo")
    assert msg.success is True
    assert recorded[1][0] == ["/mock/agentapi", "send-message", "--as-user", "--title=Step", cid, "Next"]

    meta = client.get_metadata(cid)
    assert meta is not None
    assert meta.title == "Codebase Architect"
    assert meta.workspaces[0].workspaceFolderAbsoluteUri == "file:///tmp/repo"


def test_agentapi_client_agy_usage_and_print(tmp_path: Path):
    def runner(cmd, **kwargs):
        if cmd[1:] == ["usage", "--json"]:
            payload = {
                "status": "SUCCESS",
                "command": {"data": {"groups": [{"name": "Gemini", "windows": []}]}},
            }
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload), stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="model answer", stderr="")

    client = AgentAPIClient(agy_binary_path="/mock/agy", command_runner=runner)
    usage = client.get_agy_usage()
    assert usage.success is True
    assert len(usage.groups) == 1

    print_res = client.run_agy_print("hi", model="gemini-3.8-flash-medium", use_flag_prompt=True)
    assert print_res.success is True
    assert print_res.output == "model answer"

    mock_popen = MagicMock()
    opened = client.open_in_agy(tmp_path / "demo.py", line=42, popen=mock_popen)
    assert opened is True
    mock_popen.assert_called_once()
