#!/usr/bin/env python3
"""
Non-agent Antigravity account quota query utility.
Fetches live quota group snapshots via `agy usage --json` without invoking any agent or AgentAPIClient.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Dict, Optional

from gravitron_sdk.process_runner import ProcessInvocation, ProcessRunner, SubprocessRunner
from gravitron_sdk.telemetry.models import AgyUsageResponse


def _resolve_agy_binary() -> Optional[str]:
    env_override = os.environ.get("AGY_BINARY_PATH")
    candidates = [Path(env_override).expanduser()] if env_override else []
    home = Path.home()
    candidates.extend(
        [
            home / ".gemini" / "bin" / "agy",
            home / ".local" / "bin" / "agy",
            home / ".gemini" / "antigravity-cli" / "bin" / "agy",
        ]
    )
    which_path = shutil.which("agy")
    if which_path:
        candidates.append(Path(which_path))

    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    return None


def fetch_agy_usage(
    *,
    timeout_seconds: int = 10,
    binary_path: Optional[str] = None,
    env: Optional[Dict[str, str]] = None,
    runner: Optional[ProcessRunner] = None,
) -> AgyUsageResponse:
    """Queries `agy usage --json` and returns a strongly typed AgyUsageResponse."""
    if runner is None and os.environ.get("DISABLE_AGY") == "1":
        return AgyUsageResponse(
            success=False,
            returncode=1,
            error="agy usage --json skipped via DISABLE_AGY=1",
        )

    exe = binary_path or _resolve_agy_binary()
    if not exe:
        return AgyUsageResponse(
            success=False,
            returncode=127,
            error="Could not locate the 'agy' CLI binary.",
        )

    proc_env = dict(env if env is not None else os.environ)
    proc_env.setdefault("NO_COLOR", "1")
    proc_env.setdefault("TERM", "dumb")

    active_runner = runner if runner is not None else SubprocessRunner()
    try:
        proc = active_runner.run(
            ProcessInvocation(
                cmd=[exe, "usage", "--json"],
                env=proc_env,
                timeout_seconds=timeout_seconds,
            )
        )
    except TimeoutError:
        return AgyUsageResponse(
            success=False,
            returncode=124,
            error=f"agy usage --json timed out after {timeout_seconds}s",
        )
    except Exception as exc:
        return AgyUsageResponse(
            success=False,
            returncode=1,
            error=str(exc),
        )

    if proc.timed_out:
        return AgyUsageResponse(
            success=False,
            returncode=124,
            error=f"agy usage --json timed out after {timeout_seconds}s",
        )

    if proc.returncode != 0 or not (proc.stdout or "").strip():
        return AgyUsageResponse(
            success=False,
            returncode=proc.returncode,
            error=(proc.stderr or proc.stdout or f"agy usage --json returned rc={proc.returncode}").strip(),
        )

    try:
        payload = json.loads(proc.stdout)
    except Exception as exc:
        return AgyUsageResponse(
            success=False,
            returncode=proc.returncode,
            error=f"Failed to parse agy usage JSON: {exc}",
        )

    if not isinstance(payload, dict):
        return AgyUsageResponse(
            success=False,
            returncode=proc.returncode,
            error="Unexpected non-object payload from agy usage --json",
        )

    status = str(payload.get("status") or "")
    groups = (payload.get("command") or {}).get("data", {}).get("groups", [])
    if status != "SUCCESS" or not isinstance(groups, list) or not groups:
        return AgyUsageResponse(
            success=False,
            status=status,
            groups=groups if isinstance(groups, list) else [],
            raw_json=payload,
            error=f"agy usage status={status!r} returned {len(groups) if isinstance(groups, list) else 0} groups",
            returncode=proc.returncode,
        )

    return AgyUsageResponse(
        success=True,
        status=status,
        groups=groups,
        raw_json=payload,
        returncode=proc.returncode,
    )
