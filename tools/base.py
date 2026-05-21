"""Tool interface and registry.

The agent loop talks to tools through this surface only. Each tool declares:
  - a `name` the model uses to invoke it
  - a `description` the model reads to decide *when* to invoke it
  - an `input_schema` (JSON Schema) the model fills in to invoke it

A tool's `run()` returns a `ToolResult` carrying both a string (what the model
sees on the next turn) and an optional structured `data` payload (what the
trace and citation layer consume).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar

from pydantic import BaseModel, Field


class ToolResult(BaseModel):
    """Result returned by a tool.

    Attributes:
        ok: False signals an error to the agent loop (still reported to the
            model, but flagged in the trace).
        content: Text the model will read on its next turn. Keep it compact —
            this is what the model "sees".
        data: Structured payload for the trace / UI layer (e.g. retrieved
            chunk IDs and scores for citations). Never required by the model.
    """

    ok: bool = True
    content: str
    data: dict[str, Any] = Field(default_factory=dict)


class Tool(ABC):
    """Abstract base class for an agent-callable tool."""

    name: ClassVar[str]
    description: ClassVar[str]
    input_schema: ClassVar[dict[str, Any]]

    @abstractmethod
    def run(self, **kwargs: Any) -> ToolResult:
        """Execute the tool. Keyword arguments come from the model's
        tool-use block and have already been validated against the
        `input_schema` by the agent loop."""

    def to_anthropic_schema(self) -> dict[str, Any]:
        """Render the tool definition for the Anthropic Messages API."""
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
        }


class ToolRegistry:
    """Name → Tool lookup, plus bulk schema export for the API call."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Tool {tool.name!r} already registered")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool:
        if name not in self._tools:
            raise KeyError(f"Unknown tool: {name!r}")
        return self._tools[name]

    def names(self) -> list[str]:
        return list(self._tools)

    def all(self) -> list[Tool]:
        return list(self._tools.values())

    def anthropic_schemas(self) -> list[dict[str, Any]]:
        return [t.to_anthropic_schema() for t in self._tools.values()]
