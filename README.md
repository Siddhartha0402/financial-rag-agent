---
title: Agentic RAG
emoji: 📊
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
short_description: Tool-calling agent over financial PDFs with a live reasoning trace
---

# agentic-rag

A tool-calling agent that answers questions about financial PDFs (10-Ks, 10-Qs, earnings releases) using retrieval, arithmetic, and document listing as discrete tools. Built from scratch on the Anthropic Messages API — no LangChain, no opaque framework.

The agent decides when to retrieve, when to calculate, and when to refine its query and search again. Every step is captured in a reasoning trace that the CLI and web UI render live.

## What's inside

| Layer        | What it does                                                                                                          |
| ------------ | --------------------------------------------------------------------------------------------------------------------- |
| `rag/`       | PDF → text → chunks (`pypdf`), embeddings (`sentence-transformers/all-MiniLM-L6-v2`), numpy cosine store behind a `Retriever` interface (Pinecone-swappable) |
| `tools/`     | Base `Tool` class + registry. Three tools: `retrieve`, `calculator` (AST-safe), `list_documents`                      |
| `agent/`     | Hand-rolled tool-use loop on `claude-sonnet-4-5`. `Agent.run()` is a generator yielding `TraceStep` events            |
| `cli.py`     | Typer + Rich CLI with a color-coded live trace                                                                        |
| `api/`       | FastAPI app: `/ingest`, `/ask` (Server-Sent Events), `/documents`, plus a single-file dev-tool-style streaming web UI |

## Stack

- Python 3.11
- Anthropic Messages API + tool use (`claude-sonnet-4-5`)
- `sentence-transformers` MiniLM embeddings (CPU)
- `pypdf` for extraction
- FastAPI + SSE for streaming traces

## Quick start (local)

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...

# CLI
python cli.py ingest path/to/10k.pdf
python cli.py ask "what was Q3 revenue and how did it grow YoY?"

# Web
uvicorn api.server:app --reload
# → http://127.0.0.1:8000
```

## Deploy to Hugging Face Spaces

The YAML frontmatter at the top of this README is what configures the Space.

1. Create a new Space — **SDK: Docker**, **Hardware: CPU basic** (free).
2. Push this repo to the Space's git remote.
3. Add `ANTHROPIC_API_KEY` as a **Space secret** (Settings → Variables and secrets).
4. *(Optional)* Enable persistent storage so the vector index survives restarts.

The container listens on `:7860`, pre-bakes the embedding model into the image so cold-start is instant, and persists the index at `/data/index`.

## Folder layout

```
.
├── Dockerfile
├── requirements.txt
├── cli.py
├── agent/    core.py, trace.py
├── rag/      ingest.py, embeddings.py, store.py
├── tools/    base.py, retrieve.py, calculator.py, list_documents.py
└── api/      server.py, static/index.html
```

## Notes

- Chunks are character-windowed (1200 chars, 200 overlap) — robust to messy PDF tables.
- Tool errors don't kill the loop: they become `is_error: true` `tool_result` blocks so the model gets a chance to recover.
- Citations are accumulated from `retrieve` calls; the final answer carries an evidence pool the UI renders inline as clickable badges.
