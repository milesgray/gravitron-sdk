#!/usr/bin/env python3
"""Tests for AgentAPIClient binary discovery, ProcessRunner seam, and AgentAPI commands."""

import asyncio
import json
import os
import socket
from pathlib import Path

from gravitron_sdk.client import AgentAPIClient, resolve_live_antigravity_env
from gravitron_sdk.models import ModelTier
from gravitron_sdk.process_runner import FakeProcessRunner, ProcessInvocation, ProcessResult
from gravitron_sdk.telemetry.quota import fetch_agy_usage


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


def test_agentapi_client_new_conversation_send_and_metadata():
    cid = "11111111-2222-3333-4444-555555555555"
    meta_payload = {
        "response": {
            "conversationMetadata": {
                "metadata": {
                    "title": "Codebase Architect",
                    "workspaces": [{"workspaceFolderAbsoluteUri": "file:///tmp/repo"}],
                }
            }
        }
    }

    def handler(inv: ProcessInvocation) -> ProcessResult:
        if inv.cmd[1] == "new-conversation":
            return ProcessResult(returncode=0, stdout=f"Started {cid}\n")
        if inv.cmd[1] == "get-conversation-metadata":
            return ProcessResult(returncode=0, stdout=json.dumps(meta_payload))
        return ProcessResult(returncode=0, stdout="ok")

    runner = FakeProcessRunner(handler=handler)
    client = AgentAPIClient(
        binary_path="/mock/agentapi",
        runner=runner,
        env_resolver=lambda: {"ANTIGRAVITY_LS_ADDRESS": "localhost:9999"},
    )

    res = client.new_conversation("Hello", model=ModelTier.PRO, title="T", profile="arch", cwd="/tmp/repo", timeout_seconds=30)
    assert res.success is True
    assert res.conversation_id == cid
    assert res.returncode == 0
    assert runner.invocations[0].cmd == [
        "/mock/agentapi",
        "new-conversation",
        "--model=pro",
        "--title=T",
        "--profile=arch",
        "Hello",
    ]
    assert runner.invocations[0].cwd == "/tmp/repo"
    assert runner.invocations[0].env == {"ANTIGRAVITY_LS_ADDRESS": "localhost:9999"}

    msg = client.send_message(cid, "Next", title="Step", as_user=True, cwd="/tmp/repo")
    assert msg.success is True
    assert msg.returncode == 0
    assert runner.invocations[1].cmd == [
        "/mock/agentapi",
        "send-message",
        "--as-user",
        "--title=Step",
        cid,
        "Next",
    ]
    assert runner.invocations[1].cwd == "/tmp/repo"

    meta = client.get_metadata(cid)
    assert meta is not None
    assert meta.title == "Codebase Architect"
    assert meta.workspaces[0].workspaceFolderAbsoluteUri == "file:///tmp/repo"


def test_agentapi_client_async_methods():
    cid = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
    runner = FakeProcessRunner(
        responses=[
            ProcessResult(returncode=0, stdout=f"Session: {cid}\n"),
            ProcessResult(returncode=0, stdout="ack"),
        ]
    )
    client = AgentAPIClient(
        binary_path="/mock/agentapi",
        runner=runner,
        env_resolver=lambda: {"ANTIGRAVITY_LS_ADDRESS": "localhost:4242"},
    )

    async def _run():
        conv = await client.new_conversation_async("Start async", model=ModelTier.FLASH, title="Async")
        msg = await client.send_message_async(cid, "Follow up", as_user=True)
        return conv, msg

    conv, msg = asyncio.run(_run())
    assert conv.success is True
    assert conv.conversation_id == cid
    assert msg.success is True
    assert msg.output == "ack"
    assert runner.invocations[0].cmd == ["/mock/agentapi", "new-conversation", "--model=flash", "--title=Async", "Start async"]
    assert runner.invocations[1].cmd == ["/mock/agentapi", "send-message", "--as-user", cid, "Follow up"]


def test_agentapi_client_timeouts_and_nonzero_exit():
    runner = FakeProcessRunner(
        responses=[
            ProcessResult(returncode=124, timed_out=True),
            ProcessResult(returncode=2, stdout="", stderr="boom"),
            ProcessResult(returncode=124, timed_out=True),
            ProcessResult(returncode=3, stdout="bad", stderr=""),
        ]
    )
    client = AgentAPIClient(binary_path="/mock/agentapi", runner=runner, env_resolver=dict)

    sync_timeout = client.new_conversation("Hi", timeout_seconds=15)
    assert sync_timeout.success is False
    assert sync_timeout.timed_out is True
    assert sync_timeout.returncode == 124
    assert "timed out after 15s" in (sync_timeout.error or "")

    sync_err = client.send_message("cid-1", "Hi")
    assert sync_err.success is False
    assert sync_err.timed_out is False
    assert sync_err.returncode == 2
    assert sync_err.error == "boom"

    async def _run():
        t_res = await client.send_message_async("cid-1", "Hi", timeout_seconds=20)
        e_res = await client.new_conversation_async("Hi")
        return t_res, e_res

    async_timeout, async_err = asyncio.run(_run())
    assert async_timeout.success is False
    assert async_timeout.timed_out is True
    assert "timed out after 20s" in (async_timeout.error or "")

    assert async_err.success is False
    assert async_err.returncode == 3
    assert async_err.error == "bad"


def test_fetch_agy_usage_utility():
    payload = {
        "status": "SUCCESS",
        "command": {"data": {"groups": [{"name": "Gemini", "windows": []}]}},
    }
    runner = FakeProcessRunner(
        responses=[
            ProcessResult(returncode=0, stdout=json.dumps(payload)),
            ProcessResult(returncode=124, timed_out=True),
            ProcessResult(returncode=1, stderr="auth error"),
        ]
    )

    usage = fetch_agy_usage(binary_path="/mock/agy", runner=runner)
    assert usage.success is True
    assert len(usage.groups) == 1
    assert runner.invocations[0].cmd == ["/mock/agy", "usage", "--json"]

    timed_out = fetch_agy_usage(binary_path="/mock/agy", timeout_seconds=5, runner=runner)
    assert timed_out.success is False
    assert timed_out.returncode == 124
    assert "timed out after 5s" in (timed_out.error or "")

    failed = fetch_agy_usage(binary_path="/mock/agy", runner=runner)
    assert failed.success is False
    assert failed.returncode == 1
    assert failed.error == "auth error"
