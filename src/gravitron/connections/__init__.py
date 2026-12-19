"""Connections package: one sub-package per connection strategy."""

from gravitron.connections.agentapi import (
    AgentAPIAgentConfig,
    AgentAPIConnection,
    AgentAPIConnectionStrategy,
    GravitronAgentConfig,
    LocalAgentConfig,
    TranscriptStreamer,
)

__all__ = [
    "AgentAPIAgentConfig",
    "GravitronAgentConfig",
    "LocalAgentConfig",
    "AgentAPIConnection",
    "AgentAPIConnectionStrategy",
    "TranscriptStreamer",
]
