"""AgentAPI connection strategy package.

Extends the ``google.antigravity`` connection ABCs (``Connection``,
``ConnectionStrategy``, ``AgentConfig``) with a backend that drives the local
``agentapi`` CLI. Follows upstream's package-per-strategy convention.
"""

from gravitron.connections.agentapi.agentapi_config import (
    AgentAPIAgentConfig,
    GravitronAgentConfig,
    LocalAgentConfig,
)
from gravitron.connections.agentapi.agentapi_connection import (
    AgentAPIConnection,
    AgentAPIConnectionStrategy,
)
from gravitron.connections.agentapi.transcript_streamer import TranscriptStreamer

__all__ = [
    "AgentAPIAgentConfig",
    "GravitronAgentConfig",
    "LocalAgentConfig",
    "AgentAPIConnection",
    "AgentAPIConnectionStrategy",
    "TranscriptStreamer",
]
