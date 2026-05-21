"""Reasoning trace: one TraceStep per observable event in the agent loop."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal


StepKind = Literal[
    "user",         # the input question
    "thinking",     # assistant text between/before tool calls
    "tool_call",    # model invoked a tool
    "tool_result",  # tool returned (success or error)
    "answer",       # final assistant text
    "error",        # unrecoverable loop/API error
]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


@dataclass
class TraceStep:
    kind: StepKind
    content: str
    data: dict[str, Any] = field(default_factory=dict)
    ts: str = field(default_factory=_utc_now)

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "content": self.content, "data": self.data, "ts": self.ts}
