"""Outcome-branch tests for the AgentAPIClient command lifecycle (via FakeProcessRunner only)."""

import asyncio
from typing import Any, Dict, List

import pytest

from gravitron.client import AgentAPIClient
from gravitron.process_runner import FakeProcessRunner, ProcessResult

CID = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"


def _client(responses, binary_path="/mock/agentapi"):
    runner = FakeProcessRunner(responses=responses)
    client = AgentAPIClient(binary_path=binary_path, runner=runner, env_resolver=dict)
    events: List[Dict[str, Any]] = []
    client._record_telemetry = lambda **kw: events.append(kw)  # type: ignore[method-assign]
    return client, events


def _call(client, op, is_async, **kw):
    if op == "new":
        fn = client.new_conversation_async if is_async else client.new_conversation
        args = ("hi",)
    else:
        fn = client.send_message_async if is_async else client.send_message
        args = ("rid", "hi")
    if is_async:
        return asyncio.run(fn(*args, **kw))
    return fn(*args, **kw)


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("op", ["new", "send"])
def test_runner_exception(op, is_async):
    client, events = _client([RuntimeError("kaboom")])
    r = _call(client, op, is_async)
    assert r.success is False and r.error == "kaboom" and r.timed_out is False
    assert r.returncode is None
    assert events[0]["success"] is False and events[0]["error"] == "kaboom"


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("op,verb", [("new", "new-conversation"), ("send", "send-message")])
def test_timeout_error_maps_to_124(op, verb, is_async):
    client, events = _client([TimeoutError("slow")])
    r = _call(client, op, is_async, timeout_seconds=7)
    assert r.success is False and r.timed_out is True and r.returncode == 124
    assert r.error == f"agentapi {verb} timed out after 7s"
    assert events[0]["timed_out"] is True and events[0]["error"] == r.error


@pytest.mark.parametrize("is_async", [False, True])
def test_timeout_result_message(is_async):
    client, _ = _client([ProcessResult(returncode=124, timed_out=True)] * 2)
    assert _call(client, "new", is_async, timeout_seconds=3).error == (
        "agentapi new-conversation timed out after 3s"
    )
    assert _call(client, "send", is_async, timeout_seconds=4).error == (
        "agentapi send-message timed out after 4s"
    )


def test_nonzero_exit_error_fallbacks():
    client, events = _client(
        [
            ProcessResult(returncode=2, stdout="out", stderr="err"),
            ProcessResult(returncode=5),
        ]
    )
    assert client.new_conversation("hi").error == "err"
    r = client.send_message("rid", "hi")
    assert r.error == "Process exited with code 5" and r.returncode == 5
    assert [e["success"] for e in events] == [False, False]


def test_new_conversation_success_records_id_and_raw():
    client, events = _client([ProcessResult(returncode=0, stdout=f" Session {CID}\n")])
    r = client.new_conversation("hi", profile="p")
    assert r.success and r.conversation_id == CID and r.returncode == 0
    assert r.output == r.raw_output == f"Session {CID}"
    assert events[0]["conversation_id"] == CID and events[0]["profile"] == "p"
    assert events[0]["success"] is True


def test_send_message_success_records_recipient():
    client, events = _client([ProcessResult(returncode=0, stdout="ack")])
    r = client.send_message("rid", "hi")
    assert r.success and r.recipient_id == "rid" and r.output == "ack"
    assert events[0]["conversation_id"] == "rid" and events[0]["prompt"] == "hi"


@pytest.mark.parametrize("is_async", [False, True])
def test_missing_binary_is_exception_outcome(is_async, monkeypatch):
    monkeypatch.setattr(AgentAPIClient, "resolve_binary_path", staticmethod(lambda: None))
    client, events = _client([], binary_path=None)
    r = _call(client, "new", is_async)
    assert r.success is False and "agentapi" in (r.error or "")
    assert events[0]["duration_ms"] == 0.0
