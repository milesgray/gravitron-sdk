"""
Declarative agent configuration for AgentAPI connections.

Subclasses the Google Antigravity SDK ``AgentConfig`` so that any ``Agent``
routes execution through the local ``agentapi`` CLI (personal Antigravity
quota) instead of the Gemini API / Vertex AI.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Optional

import pydantic

from google.antigravity import types
from google.antigravity.connections import connection

from gravitron.models import ModelTier

DEFAULT_APP_DATA_DIR = Path.home() / ".gemini" / "antigravity-ide"
APP_DATA_DIR_CANDIDATES = (
    Path.home() / ".gemini" / "antigravity",
    Path.home() / ".gemini" / "antigravity-ide",
)

# Fields shared with google.antigravity.AgentConfig that carry over verbatim
# when converting an upstream LocalAgentConfig.
_PASSTHROUGH_FIELDS = (
    "system_instructions",
    "capabilities",
    "tools",
    "policies",
    "hooks",
    "triggers",
    "mcp_servers",
    "workspaces",
    "conversation_id",
    "session_continuation_mode",
    "save_dir",
    "response_schema",
    "skills_paths",
    "inline_skills",
    "subagents",
    "debug_config",
    "retry_config",
    "budget_config",
    "compaction_config",
)


_LIST_FIELDS = (
    "tools", "policies", "hooks", "triggers", "mcp_servers", "workspaces", "skills_paths",
)


def resolve_app_data_dir(explicit: Optional[str] = None) -> str:
    """Resolve the Antigravity app data dir that holds ``brain/`` transcripts."""
    import os

    if explicit:
        return str(Path(explicit).expanduser())
    env_dir = os.environ.get("ANTIGRAVITY_APP_DATA_DIR")
    if env_dir:
        return str(Path(env_dir).expanduser())
    for candidate in APP_DATA_DIR_CANDIDATES:
        if (candidate / "brain").is_dir():
            return str(candidate)
    return str(DEFAULT_APP_DATA_DIR)


class GravitronAgentConfig(connection.AgentConfig):
    """Canonical config for an Agent on the local Antigravity AgentAPI transport.

    Drop-in replacement for ``LocalAgentConfig`` (also exported as
    ``AgentAPIAgentConfig``).

    Accepts the full ``google.antigravity.LocalAgentConfig`` signature; cloud-only
    fields (``api_key``, ``vertex``, ``project``, ``location``, ``env``) are kept
    for compatibility but have no effect on the agentapi transport.
    """

    model: ModelTier = pydantic.Field(default=ModelTier.FLASH)
    models: Optional[List[types.ModelTarget]] = None
    title: Optional[str] = None
    profile: Optional[str] = None
    binary_path: Optional[str] = None
    timeout_seconds: int = pydantic.Field(default=120, ge=5, le=600)
    active_project: Optional[str] = None
    plugin_slug: str = "default"
    agent_id: Optional[str] = None
    enable_telemetry: bool = True
    # Cloud-only LocalAgentConfig fields, accepted and ignored.
    api_key: Optional[str] = None
    vertex: Optional[bool] = None
    project: Optional[str] = None
    location: Optional[str] = None
    env: Optional[dict[str, str]] = None

    @pydantic.model_validator(mode="before")
    @classmethod
    def _normalize_inputs(cls, data: Any) -> Any:
        """Apply gravitron defaults/coercions to keyword input."""
        if not isinstance(data, dict):
            return data
        data = {k: v for k, v in data.items() if v is not None}
        data["model"] = ModelTier.from_any(data.get("model"), models=data.get("models"))
        data["app_data_dir"] = resolve_app_data_dir(data.get("app_data_dir"))
        data.setdefault(
            "capabilities",
            types.CapabilitiesConfig(enabled_tools=types.BuiltinTools.read_only()),
        )
        for key in _LIST_FIELDS:
            data[key] = list(data.get(key) or [])
        if not data["workspaces"] and data.get("active_project"):
            data["workspaces"] = [data["active_project"]]
        return data

    @classmethod
    def from_local_config(cls, config: connection.AgentConfig) -> "GravitronAgentConfig":
        """Convert any upstream ``AgentConfig`` (e.g. ``LocalAgentConfig``) to Gravitron.

        Preserves instructions, tools, policies, hooks, triggers, workspaces and
        other shared fields, and maps ``model``/``models`` to a ``ModelTier``.
        """
        if isinstance(config, cls):
            return config
        data: dict[str, Any] = {}
        for field in _PASSTHROUGH_FIELDS:
            if hasattr(config, field):
                value = getattr(config, field)
                if value is not None:
                    data[field] = value
        app_data_dir = getattr(config, "app_data_dir", None)
        models = getattr(config, "models", None)
        return cls(
            model=getattr(config, "model", None),
            # Upstream fills ``models`` with Gemini defaults; only use it when
            # no explicit shorthand model was given.
            models=models,
            app_data_dir=app_data_dir,
            **data,
        )

    def eval(self, thinking_level: Optional[types.ThinkingLevel] = None):  # type: ignore[override]
        """Evaluation presets; thinking level is not configurable over agentapi."""
        return super().eval(thinking_level=None)

    def create_strategy(
        self,
        *,
        tool_runner: Any,
        hook_runner: Any,
    ) -> connection.ConnectionStrategy:
        """Instantiates the AgentAPIConnectionStrategy for this configuration."""
        from gravitron.connections.agentapi.agentapi_connection import AgentAPIConnectionStrategy

        return AgentAPIConnectionStrategy(
            config=self,
            tool_runner=tool_runner,
            hook_runner=hook_runner,
        )


# Drop-in aliases: ``from gravitron import LocalAgentConfig`` etc.
AgentAPIAgentConfig = GravitronAgentConfig
LocalAgentConfig = GravitronAgentConfig

GravitronAgentConfig.model_rebuild()
