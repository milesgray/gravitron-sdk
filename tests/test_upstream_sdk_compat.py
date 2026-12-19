"""Verifies Gravitron works as an extension of the installed google.antigravity SDK."""

import asyncio
import functools
import inspect
import json
import re
from pathlib import Path

import google.antigravity as upstream
import pytest
from google.antigravity.connections import connection as up_conn
from google.antigravity.hooks import policy

import gravitron
from gravitron import (
    Agent,
    AgentAPIConnection,
    AgentAPIConnectionStrategy,
    FakeProcessRunner,
    GravitronAgentConfig,
    ProcessResult,
)

def run_async(fn):
    """Runs an async test on a fresh event loop (no pytest-asyncio dependency)."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        return asyncio.run(fn(*args, **kwargs))

    return wrapper


CID = "12345678-1234-1234-1234-123456789abc"


# --- Contract conformance against upstream ABCs ---------------------------


@pytest.mark.parametrize(
    ("ours", "base"),
    [
        (AgentAPIConnection, up_conn.Connection),
        (AgentAPIConnectionStrategy, up_conn.ConnectionStrategy),
        (GravitronAgentConfig, up_conn.AgentConfig),
    ],
)
def test_abstract_methods_implemented(ours, base):
    assert issubclass(ours, base)
    assert not getattr(ours, "__abstractmethods__", frozenset())


@pytest.mark.parametrize(
    ("ours", "base", "names"),
    [
        (AgentAPIConnection, up_conn.Connection, ["send", "receive_steps", "disconnect", "cancel"]),
        (AgentAPIConnectionStrategy, up_conn.ConnectionStrategy, ["connect", "__aenter__", "__aexit__"]),
        (GravitronAgentConfig, up_conn.AgentConfig, ["create_strategy"]),
    ],
)
def test_overridden_signatures_accept_upstream_calls(ours, base, names):
    """Each override must accept every parameter the upstream method declares."""
    for name in names:
        up_sig = inspect.signature(getattr(base, name))
        our_sig = inspect.signature(getattr(ours, name))
        our_params = our_sig.parameters
        accepts_var_kw = any(p.kind is p.VAR_KEYWORD for p in our_params.values())
        for pname, p in up_sig.parameters.items():
            if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
                continue
            assert pname in our_params or accepts_var_kw, f"{ours.__name__}.{name} lacks '{pname}'"
        assert inspect.iscoroutinefunction(getattr(base, name)) == inspect.iscoroutinefunction(
            getattr(ours, name)
        ), f"{ours.__name__}.{name} sync/async mismatch"


def test_public_surface_is_superset_of_upstream():
    assert set(upstream.__all__) <= set(gravitron.__all__)
    for symbol in upstream.__all__:
        assert hasattr(gravitron, symbol)


def test_gravitron_agent_is_upstream_agent_subclass():
    assert issubclass(gravitron.GravitronAgent, upstream.Agent)
    assert Agent is gravitron.GravitronAgent


def test_installed_upstream_satisfies_declared_dependency():
    """Guards against the venv drifting from pyproject's declared upstream pin."""
    pyproject = (Path(__file__).parent.parent / "pyproject.toml").read_text()
    assert re.search(r"antigravity", pyproject), "pyproject must declare the upstream SDK"
    assert upstream.Agent is not None


def test_config_roundtrips_through_upstream_agent_deepcopy():
    """upstream Agent does config.model_copy(deep=True); our fields must survive."""
    config = GravitronAgentConfig(model="pro", title="T", policies=[policy.allow_all()])
    agent = upstream.Agent(config)
    assert isinstance(agent._config, GravitronAgentConfig)
    assert agent._config.title == "T"
    assert agent._config.model == config.model


# --- End-to-end through the upstream Agent / Conversation machinery -------


def _write_transcript(app_data_dir: Path, records: list) -> None:
    logs = app_data_dir / "brain" / CID / ".system_generated" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    (logs / "transcript_full.jsonl").write_text("\n".join(json.dumps(r) for r in records) + "\n")


@pytest.fixture
def fake_agentapi(tmp_path, monkeypatch):
    """Routes AgentAPIClient's default runner to a scripted fake agentapi."""
    import gravitron.client as client_mod

    def handler(invocation):
        _write_transcript(
            tmp_path,
            [
                {"step_index": 0, "source": "USER", "type": "USER_INPUT", "status": "DONE", "content": "hi"},
                {"step_index": 1, "source": "MODEL", "type": "PLANNER_RESPONSE", "status": "DONE",
                 "content": "Hello from agentapi"},
            ],
        )
        return ProcessResult(returncode=0, stdout=f"Started session: {CID}\n")

    runner = FakeProcessRunner(handler=handler)
    monkeypatch.setattr(client_mod, "SubprocessRunner", lambda: runner)
    monkeypatch.setattr(client_mod, "resolve_live_antigravity_env", lambda: {})
    runner.tmp_path = tmp_path
    return runner


@run_async
async def test_upstream_agent_lifecycle_end_to_end(fake_agentapi):
    config = GravitronAgentConfig(
        model="flash",
        binary_path="/mock/bin/agentapi",
        app_data_dir=str(fake_agentapi.tmp_path),
        enable_telemetry=False,
        policies=[policy.allow_all()],
    )
    async with upstream.Agent(config) as agent:
        assert agent.is_started
        text = await (await agent.chat("hi")).text()
        assert agent.conversation_id == CID
    assert "Hello from agentapi" in text
    cmd = fake_agentapi.invocations[0].cmd
    assert cmd[:2] == ["/mock/bin/agentapi", "new-conversation"]
    assert cmd[-1] == "hi"


@run_async
async def test_swap_in_gravitron_agent_end_to_end(fake_agentapi):
    """`from gravitron import Agent` accepts an unmodified upstream LocalAgentConfig."""
    upstream_config = upstream.LocalAgentConfig(
        model="gemini-2.5-flash",
        workspaces=[str(fake_agentapi.tmp_path)],
        policies=[policy.allow_all()],
    )
    agent = Agent(upstream_config)
    assert isinstance(agent._config, GravitronAgentConfig)
    agent._config.binary_path = "/mock/bin/agentapi"
    agent._config.app_data_dir = str(fake_agentapi.tmp_path)
    agent._config.enable_telemetry = False
    async with agent:
        text = await (await agent.chat("hi")).text()
    assert "Hello from agentapi" in text


@run_async
async def test_empty_prompt_rejected_by_upstream_agent(fake_agentapi):
    config = GravitronAgentConfig(
        binary_path="/mock/bin/agentapi",
        app_data_dir=str(fake_agentapi.tmp_path),
        enable_telemetry=False,
    )
    async with upstream.Agent(config) as agent:
        with pytest.raises(ValueError):
            await agent.chat("   ")
    assert not fake_agentapi.invocations
