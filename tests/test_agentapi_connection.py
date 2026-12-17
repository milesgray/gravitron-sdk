#!/usr/bin/env python3
"""
Unit and integration test suite for AgentAPI Connection Strategy and Gravitron SDK.
"""

import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from google.antigravity import types
from gravitron_sdk import (
    Agent,
    AgentAPIAgentConfig,
    AgentAPIClient,
    AgentAPIConnection,
    AgentAPIConnectionStrategy,
    Context7Client,
    FakeProcessRunner,
    ProcessResult,
    TranscriptStreamer,
)
from gravitron_sdk.models import ModelTier, TranscriptStepRecord


class TestAgentAPIAgentConfig(unittest.TestCase):
    """Tests for declarative AgentAPIAgentConfig."""

    def test_default_config(self):
        config = AgentAPIAgentConfig()
        self.assertEqual(config.model, ModelTier.FLASH)
        self.assertEqual(config.timeout_seconds, 120)
        self.assertIsNotNone(config.app_data_dir)

    def test_custom_config(self):
        config = AgentAPIAgentConfig(
            model="pro",
            title="Architecture Reviewer",
            profile="architect",
            timeout_seconds=45,
        )
        self.assertEqual(config.model, ModelTier.PRO)
        self.assertEqual(config.title, "Architecture Reviewer")
        self.assertEqual(config.profile, "architect")
        self.assertEqual(config.timeout_seconds, 45)

    def test_create_strategy(self):
        config = AgentAPIAgentConfig()
        strategy = config.create_strategy(tool_runner=None, hook_runner=None)
        self.assertIsInstance(strategy, AgentAPIConnectionStrategy)


class TestTranscriptStreamer(unittest.IsolatedAsyncioTestCase):
    """Tests for the asynchronous transcript streamer."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.app_data_dir = Path(self.temp_dir.name)
        self.conv_id = "test-conv-12345678-1234-1234-1234-123456789abc"
        self.logs_dir = self.app_data_dir / "brain" / self.conv_id / ".system_generated" / "logs"
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.transcript_file = self.logs_dir / "transcript_full.jsonl"

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_parse_record_to_step(self):
        streamer = TranscriptStreamer(self.conv_id, self.app_data_dir)
        record = TranscriptStepRecord(
            step_index=1,
            source="MODEL",
            type="PLANNER_RESPONSE",
            status="DONE",
            content="Plan execution in progress.",
            tool_calls=[{"name": "view_file", "id": "call-1", "arguments": {"path": "a.txt"}}],
        )
        step = streamer.parse_record_to_step(record)
        self.assertEqual(step.step_index, 1)
        self.assertEqual(step.source, types.StepSource.MODEL)
        self.assertEqual(step.status, types.StepStatus.DONE)
        self.assertEqual(step.content_delta, "Plan execution in progress.")
        self.assertIsNotNone(step.tool_calls)
        self.assertEqual(len(step.tool_calls), 1)
        self.assertEqual(step.tool_calls[0].name, "view_file")

    async def test_stream_steps_from_file(self):
        streamer = TranscriptStreamer(self.conv_id, self.app_data_dir, poll_interval=0.01)

        records = [
            {"step_index": 1, "source": "USER", "type": "USER_INPUT", "status": "DONE", "content": "Hello"},
            {"step_index": 2, "source": "MODEL", "type": "PLANNER_RESPONSE", "status": "DONE", "content": "Hi there!"},
        ]
        with open(self.transcript_file, "w") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")

        stop_event = asyncio.Event()
        stop_event.set()

        steps = []
        async for step in streamer.stream_steps(stop_event):
            steps.append(step)

        self.assertEqual(len(steps), 2)
        self.assertEqual(steps[0].content_delta, "Hello")
        self.assertEqual(steps[1].content_delta, "Hi there!")


class TestAgentAPIConnection(unittest.IsolatedAsyncioTestCase):
    """Tests for AgentAPIConnection turn lifecycle and trigger delegation."""

    async def test_send_extracts_conversation_id_and_refreshes_env(self):
        cid = "12345678-1234-1234-1234-123456789abc"
        runner = FakeProcessRunner(
            responses=[
                ProcessResult(returncode=0, stdout=f"Started session: {cid}\n"),
                ProcessResult(returncode=0, stdout="Follow-up ok\n"),
            ]
        )
        client = AgentAPIClient(
            binary_path="/mock/bin/agentapi",
            runner=runner,
            env_resolver=lambda: {"ANTIGRAVITY_LS_ADDRESS": "localhost:5150"},
            enable_telemetry=False,
        )
        conn = AgentAPIConnection(
            binary_path="/mock/bin/agentapi",
            app_data_dir=Path("/mock/app"),
            model_tier="flash",
            title="Test Session",
            client=client,
        )

        await conn.send("Initialize agent")
        await conn.wait_for_idle()

        self.assertEqual(conn.conversation_id, cid)
        self.assertTrue(conn.is_idle)
        self.assertEqual(conn._last_turn_stop_reason, types.StopReason.UNSPECIFIED)
        self.assertEqual(
            runner.invocations[0].cmd,
            ["/mock/bin/agentapi", "new-conversation", "--model=flash", "--title=Test Session", "Initialize agent"],
        )
        self.assertEqual(runner.invocations[0].env, {"ANTIGRAVITY_LS_ADDRESS": "localhost:5150"})

        await conn.send("Next step")
        await conn.wait_for_idle()
        self.assertEqual(
            runner.invocations[1].cmd,
            ["/mock/bin/agentapi", "send-message", "--title=Test Session", cid, "Next step"],
        )

    async def test_send_trigger_notification_delegates_to_client(self):
        cid = "12345678-1234-1234-1234-123456789abc"
        runner = FakeProcessRunner(responses=[ProcessResult(returncode=0, stdout="delivered")])
        client = AgentAPIClient(
            binary_path="/mock/bin/agentapi",
            runner=runner,
            env_resolver=lambda: {"ANTIGRAVITY_LS_ADDRESS": "localhost:6060"},
            enable_telemetry=False,
        )
        conn = AgentAPIConnection(
            binary_path="/mock/bin/agentapi",
            app_data_dir=Path("/mock/app"),
            title="Trigger Session",
            conversation_id=cid,
            client=client,
        )

        await conn.send_trigger_notification("File changed")
        self.assertEqual(len(runner.invocations), 1)
        self.assertEqual(
            runner.invocations[0].cmd,
            ["/mock/bin/agentapi", "send-message", "--title=Trigger Session", cid, "File changed"],
        )
        self.assertEqual(runner.invocations[0].env, {"ANTIGRAVITY_LS_ADDRESS": "localhost:6060"})

        empty_conn = AgentAPIConnection(
            binary_path="/mock/bin/agentapi",
            app_data_dir=Path("/mock/app"),
            runner=runner,
            enable_telemetry=False,
        )
        await empty_conn.send_trigger_notification("Ignored")
        self.assertEqual(len(runner.invocations), 1)

    async def test_timeout_and_nonzero_exit_handling(self):
        runner = FakeProcessRunner(
            responses=[
                ProcessResult(returncode=124, timed_out=True),
                ProcessResult(returncode=1, stderr="execution failed"),
            ]
        )
        conn = AgentAPIConnection(
            binary_path="/mock/bin/agentapi",
            app_data_dir=Path("/mock/app"),
            timeout_seconds=10,
            runner=runner,
            enable_telemetry=False,
        )

        await conn.send("Slow prompt")
        await conn.wait_for_idle()
        self.assertTrue(conn.is_idle)
        self.assertEqual(conn._last_turn_stop_reason, types.StopReason.MAX_MODEL_CALLS_EXCEEDED)

        await conn.send("Failing prompt")
        await conn.wait_for_idle()
        self.assertTrue(conn.is_idle)
        self.assertEqual(conn._last_turn_stop_reason, types.StopReason.UNSPECIFIED)

    async def test_cancel_inflight_turn(self):
        runner = FakeProcessRunner(delay_seconds=1.0)
        conn = AgentAPIConnection(
            binary_path="/mock/bin/agentapi",
            app_data_dir=Path("/mock/app"),
            runner=runner,
            enable_telemetry=False,
        )

        await conn.send("Long running")
        await asyncio.sleep(0.01)
        self.assertFalse(conn.is_idle)
        await conn.cancel()
        self.assertTrue(conn.is_idle)


class TestContext7Client(unittest.TestCase):
    """Tests for the Context 7 documentation grounding client."""

    def test_resolve_library(self):
        client = Context7Client()
        self.assertEqual(client.resolve_library("antigravity"), "/google/antigravity")
        self.assertEqual(client.resolve_library("fastapi"), "/fastapi")


class TestAgentIntegration(unittest.TestCase):
    """Tests Agent compatibility with AgentAPIAgentConfig."""

    def test_agent_initialization(self):
        from google.antigravity.hooks import policy
        config = AgentAPIAgentConfig(
            model="flash",
            title="SDK Test Session",
            policies=[policy.allow_all()],
        )
        agent = Agent(config)
        self.assertIsNotNone(agent)
        self.assertEqual(agent._config.model, ModelTier.FLASH)


if __name__ == "__main__":
    unittest.main()
