"""The agent loop.

The agent talks to claude-sonnet-4-5 via the Anthropic Messages API, exposing
a fixed registry of tools. Each iteration of the loop:

  1. Sends the running message history + the tool schemas to the model.
  2. Reads the response. The response is a list of *content blocks*, each
     of which is either:
       - a TextBlock     — natural-language reasoning the user can read, OR
       - a ToolUseBlock  — a structured request to call one of our tools.
  3. If any tool_use blocks are present, we dispatch them through the
     ToolRegistry, collect the results, and continue the loop by appending
     two new messages to the history:
       a) the assistant message (the raw response.content blocks), and
       b) a user message whose content is a list of tool_result blocks
          keyed to the matching tool_use_id.
     Both are required by the API — sending tool_result blocks without
     the preceding assistant message (or vice versa) is a 400.
  4. If there are no tool_use blocks (the model decided it has answered),
     we yield the final text as an `answer` step and return.

Every observable event — model text, tool call, tool result, final answer —
is yielded as a TraceStep so the CLI and the SSE endpoint can render the
trace live without re-implementing the loop.
"""

from __future__ import annotations

import os
from typing import Iterator

from anthropic import Anthropic

from tools import ToolRegistry, ToolResult

from .trace import TraceStep


DEFAULT_MODEL = "claude-sonnet-4-5"


SYSTEM_PROMPT = """\
You are a careful financial analyst assistant with access to a corpus of
financial PDFs (10-Ks, 10-Qs, earnings releases, etc.) via tools.

You have these tools:
  - retrieve(query, k):      semantic search over the indexed documents.
  - calculator(expression):  evaluate arithmetic for any numeric reasoning.
  - list_documents():        see what documents are currently indexed.

Operating rules:
  1. Ground every factual or numerical claim in retrieved content. Cite the
     supporting chunk by its id in square brackets, like
     [acme_10k_2024_a1b2c3d4#42].
  2. If the first retrieval is weak or off-topic, refine the query and call
     retrieve again with more specific phrasing. Two or three rounds of
     retrieval is normal.
  3. For any non-trivial arithmetic — growth rates, ratios, sums — call
     calculator. Do not compute in your head.
  4. If the documents do not contain the answer, say so plainly. Do not
     invent numbers.
  5. Keep the final answer concise and put citations inline next to the
     specific claims they support.
"""


class Agent:
    def __init__(
        self,
        registry: ToolRegistry,
        *,
        model: str | None = None,
        api_key: str | None = None,
        max_iterations: int = 8,
        max_tokens: int = 2048,
        system_prompt: str = SYSTEM_PROMPT,
    ) -> None:
        # The Anthropic client reads ANTHROPIC_API_KEY from the environment
        # when api_key is None. We pass through either way.
        self.client = Anthropic(api_key=api_key) if api_key else Anthropic()
        self.model = model or os.environ.get("AGENTIC_RAG_MODEL", DEFAULT_MODEL)
        self.registry = registry
        self.max_iterations = max_iterations
        self.max_tokens = max_tokens
        self.system_prompt = system_prompt

    def run(self, question: str) -> Iterator[TraceStep]:
        """Drive the loop until end_turn (answer) or max_iterations (error).

        Yields TraceSteps as each event happens. The terminal step is either
        kind='answer' (happy path) or kind='error' (cap hit / API failure).
        """
        # 1) Emit the question so consumers (CLI, SSE) get a complete trace
        # they can render top-to-bottom.
        yield TraceStep(kind="user", content=question)

        # The Messages API is stateless — every call re-sends the entire
        # history. We own this list and grow it across iterations.
        messages: list[dict] = [{"role": "user", "content": question}]
        tool_schemas = self.registry.anthropic_schemas()

        # Pool of chunks that the model has actually seen via retrieve. We
        # attach this to the final answer step so the UI can render an
        # evidence panel even if inline citations are imperfect.
        evidence_pool: list[dict] = []

        for _ in range(self.max_iterations):
            # --- 1. ask the model ------------------------------------------
            try:
                response = self.client.messages.create(
                    model=self.model,
                    max_tokens=self.max_tokens,
                    system=self.system_prompt,
                    tools=tool_schemas,
                    messages=messages,
                )
            except Exception as e:
                yield TraceStep(kind="error", content=f"API error: {e}")
                return

            # The response carries a list of content blocks. We split them
            # into the text we'll show the user as "thinking" and the
            # tool_use blocks we need to dispatch.
            tool_uses = []
            text_parts: list[str] = []
            for block in response.content:
                if block.type == "text":
                    text_parts.append(block.text)
                elif block.type == "tool_use":
                    tool_uses.append(block)

            joined_text = "\n".join(p for p in text_parts if p.strip())

            # --- 2. terminal case: no tool calls ---------------------------
            # If the model didn't request any tools, the joined text IS the
            # answer. stop_reason will normally be "end_turn"; we treat any
            # tool-call-free response as terminal to keep the loop robust.
            if not tool_uses:
                final = joined_text or "(no text returned)"
                yield TraceStep(
                    kind="answer",
                    content=final,
                    data={"evidence": evidence_pool},
                )
                return

            # Otherwise: emit interim reasoning before dispatching tools so
            # the user sees *why* a tool is about to be called.
            if joined_text:
                yield TraceStep(kind="thinking", content=joined_text)

            # --- 3. record the assistant turn in history -------------------
            # We must append the assistant message *as-is* before the
            # corresponding tool_result blocks, or the API will reject the
            # next turn. The SDK accepts its own block objects back.
            messages.append({"role": "assistant", "content": response.content})

            # --- 4. dispatch every tool_use block --------------------------
            tool_result_blocks = []
            for tu in tool_uses:
                yield TraceStep(
                    kind="tool_call",
                    content=f"{tu.name}({_compact_args(tu.input)})",
                    data={
                        "tool": tu.name,
                        "input": tu.input,
                        "tool_use_id": tu.id,
                    },
                )

                # Look up the tool and invoke it. We convert *any* failure
                # (unknown name, bad args, runtime exception) into an
                # is_error tool_result so the model gets a chance to recover
                # on the next turn instead of crashing the loop.
                try:
                    tool = self.registry.get(tu.name)
                except KeyError:
                    result = ToolResult(ok=False, content=f"unknown tool: {tu.name}")
                else:
                    try:
                        result = tool.run(**(tu.input or {}))
                    except TypeError as e:
                        result = ToolResult(ok=False, content=f"bad arguments: {e}")
                    except Exception as e:
                        result = ToolResult(ok=False, content=f"tool error: {e}")

                yield TraceStep(
                    kind="tool_result",
                    content=result.content,
                    data={
                        "tool": tu.name,
                        "ok": result.ok,
                        "result": result.data,
                        "tool_use_id": tu.id,
                    },
                )

                # Accumulate retrieved chunks into the evidence pool.
                if tu.name == "retrieve" and result.ok:
                    for hit in result.data.get("hits", []):
                        evidence_pool.append(hit)

                tool_result_blocks.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": tu.id,
                        "content": result.content,
                        "is_error": not result.ok,
                    }
                )

            # Append the tool_result blocks as a single user message and loop.
            messages.append({"role": "user", "content": tool_result_blocks})

        # 5) Iteration cap exhausted. Yield an error step.
        yield TraceStep(
            kind="error",
            content=(
                f"hit max_iterations={self.max_iterations} without producing "
                "an answer — the model kept calling tools"
            ),
        )


def _compact_args(d: dict | None) -> str:
    """Render tool input as 'k=v, ...' for the trace label (long values truncated)."""
    if not d:
        return ""
    parts = []
    for k, v in d.items():
        s = repr(v)
        if len(s) > 60:
            s = s[:57] + "..."
        parts.append(f"{k}={s}")
    return ", ".join(parts)
