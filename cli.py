"""CLI for the agentic RAG system.

Commands:
  python cli.py ingest <pdf>     index a PDF
  python cli.py list             show indexed documents
  python cli.py ask "<question>" run the agent with a color-coded live trace
"""

from __future__ import annotations

import os
from pathlib import Path

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.rule import Rule
from rich.text import Text

from agent import Agent
from agent.trace import TraceStep
from rag import Embedder, NumpyStore, ingest as ingest_pdf
from tools import CalculatorTool, ListDocumentsTool, RetrieveTool, ToolRegistry


DEFAULT_INDEX = Path(os.environ.get("AGENTIC_RAG_INDEX", "data/index"))

app = typer.Typer(add_completion=False, no_args_is_help=True)
console = Console()


def _build_store_and_embedder() -> tuple[NumpyStore, Embedder]:
    embedder = Embedder()
    store = NumpyStore(DEFAULT_INDEX, model_name=embedder.model_name)
    return store, embedder


def _build_registry(store: NumpyStore, embedder: Embedder) -> ToolRegistry:
    reg = ToolRegistry()
    reg.register(RetrieveTool(store, embedder))
    reg.register(CalculatorTool())
    reg.register(ListDocumentsTool(store))
    return reg


@app.command()
def ingest(
    pdf_path: Path = typer.Argument(
        ..., exists=True, file_okay=True, dir_okay=False, readable=True
    ),
) -> None:
    """Ingest a PDF: extract → chunk → embed → persist."""
    console.print(Rule(f"[bold]ingesting[/bold] {pdf_path}"))
    store, embedder = _build_store_and_embedder()

    with console.status("[cyan]extracting + chunking..."):
        chunks = ingest_pdf(pdf_path)
    console.print(f"  [dim]→ {len(chunks)} chunks[/dim]")
    if not chunks:
        console.print("[yellow]no text extracted — is this a scanned PDF?[/yellow]")
        raise typer.Exit(1)

    with console.status(f"[cyan]embedding {len(chunks)} chunks..."):
        embeddings = embedder.encode(c.text for c in chunks)

    with console.status("[cyan]writing index..."):
        store.add(chunks, embeddings)

    console.print(
        f"[green]done[/green]  total chunks in store: [bold]{store.count()}[/bold]"
    )


@app.command(name="list")
def list_cmd() -> None:
    """List indexed documents."""
    store, _ = _build_store_and_embedder()
    docs = store.list_documents()
    if not docs:
        console.print("[dim]no documents indexed[/dim]")
        return
    for d in docs:
        pages = d["pages"]
        rng = f"{pages[0]}-{pages[-1]}" if pages else "?"
        console.print(
            f"• [bold]{d['doc_id']}[/bold]  {d['chunks']} chunks  pages {rng}"
        )
        console.print(f"  [dim]{d['path']}[/dim]")


@app.command()
def ask(question: str = typer.Argument(...)) -> None:
    """Ask a question against the indexed corpus."""
    store, embedder = _build_store_and_embedder()
    if store.count() == 0:
        console.print(
            "[yellow]no documents indexed yet — run "
            "`python cli.py ingest <pdf>` first[/yellow]"
        )
        raise typer.Exit(1)

    registry = _build_registry(store, embedder)
    agent = Agent(registry)

    console.print(Rule("[bold]question[/bold]"))
    console.print(Text(question, style="bold white"))
    console.print()

    for step in agent.run(question):
        _render(step)


# --- trace rendering --------------------------------------------------------

_MAX_RESULT_CHARS = 1200


def _render(step: TraceStep) -> None:
    if step.kind == "user":
        return  # already shown above the trace

    if step.kind == "thinking":
        console.print(
            Panel(
                step.content,
                title="thinking",
                border_style="dim",
                title_align="left",
            )
        )
        return

    if step.kind == "tool_call":
        console.print(f"[bold cyan]→ {step.content}[/bold cyan]")
        return

    if step.kind == "tool_result":
        ok = step.data.get("ok", True)
        color = "green" if ok else "red"
        label = "result" if ok else "tool error"
        body = step.content
        if len(body) > _MAX_RESULT_CHARS:
            extra = len(body) - _MAX_RESULT_CHARS
            body = body[:_MAX_RESULT_CHARS] + f"\n[dim]... ({extra} more chars truncated)[/dim]"
        console.print(
            Panel(body, title=label, border_style=color, title_align="left")
        )
        return

    if step.kind == "answer":
        console.print()
        console.print(Rule("[bold green]answer[/bold green]"))
        console.print(Markdown(step.content))
        evidence = step.data.get("evidence") or []
        if evidence:
            console.print()
            console.print(Rule("[bold]evidence[/bold]"))
            seen: dict[str, dict] = {}
            for h in evidence:
                seen.setdefault(h["id"], h)
            for h in seen.values():
                console.print(
                    f"[cyan]\\[{h['id']}][/cyan]  page {h['page']}  "
                    f"score={h.get('score', 0):.3f}"
                )
        return

    if step.kind == "error":
        console.print(
            Panel(step.content, title="error", border_style="red", title_align="left")
        )


if __name__ == "__main__":
    app()
