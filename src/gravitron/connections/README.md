# Gravitron Connections

Extends `google.antigravity.connections` (`Connection`, `ConnectionStrategy`,
`AgentConfig`). Each strategy lives in its own sub-package that co-locates its
implementation, config and tests, mirroring upstream.

```
connections/
├── README.md
└── agentapi/
    ├── __init__.py                  # re-exports public API
    ├── agentapi_connection.py       # AgentAPIConnection, AgentAPIConnectionStrategy
    ├── agentapi_config.py           # GravitronAgentConfig (aliases: LocalAgentConfig, AgentAPIAgentConfig)
    ├── transcript_streamer.py       # TranscriptStreamer
    ├── agentapi_connection_test.py
    └── agentapi_config_test.py
```

`GravitronAgentConfig.create_strategy()` passes itself to
`AgentAPIConnectionStrategy(config=...)`; the strategy reads settings from the
config object rather than duplicating kwargs. To add a backend, create a new
sub-package following the same pattern.
