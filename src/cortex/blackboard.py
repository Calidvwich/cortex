"""Shared JSON Blackboard protocol and Python sandbox helper for Cortex + Super Agents."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class AgentTurn:
    step: int
    agent: str
    action: str
    payload: Dict[str, Any]
    timestamp: float = field(default_factory=time.time)


@dataclass
class TaskBlackboard:
    task_id: str
    raw_query: str
    status: str = "initialized"
    next_agent: Optional[str] = "intent"
    intent_spec: Dict[str, Any] = field(default_factory=dict)
    math_spec: Dict[str, Any] = field(default_factory=dict)
    code_artifact: str = ""
    exec_result: Dict[str, Any] = field(default_factory=dict)
    verify_result: Dict[str, Any] = field(default_factory=dict)
    history: List[AgentTurn] = field(default_factory=list)

    def record_turn(self, agent: str, action: str, payload: Dict[str, Any]) -> None:
        self.history.append(
            AgentTurn(
                step=len(self.history) + 1,
                agent=agent,
                action=action,
                payload=payload,
            )
        )

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(asdict(self), f, ensure_ascii=False, indent=2)
        return path

    @classmethod
    def load(cls, path: Path) -> "TaskBlackboard":
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        history = [AgentTurn(**item) for item in data.pop("history", [])]
        return cls(history=history, **data)


def run_python_sandbox(code: str, timeout_sec: int = 5) -> Dict[str, Any]:
    """Execute generated Python code in an isolated subprocess with a hard timeout."""
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tmp:
        tmp.write(code)
        tmp_path = Path(tmp.name)

    try:
        proc = subprocess.run(
            [sys.executable, "-I", str(tmp_path)],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        return {
            "returncode": proc.returncode,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
            "timed_out": False,
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "returncode": -1,
            "stdout": exc.stdout or "",
            "stderr": f"Execution timed out after {timeout_sec}s",
            "timed_out": True,
        }
    finally:
        tmp_path.unlink(missing_ok=True)
