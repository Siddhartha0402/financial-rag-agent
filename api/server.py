"""FastAPI app: /ingest, /ask (SSE), /documents, and a minimal HTML UI.

Run: uvicorn api.server:app --reload
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from agent import Agent
from rag import Embedder, NumpyStore, ingest as ingest_pdf
from tools import CalculatorTool, ListDocumentsTool, RetrieveTool, ToolRegistry


INDEX_ROOT = Path(os.environ.get("AGENTIC_RAG_INDEX", "data/index"))
STATIC_DIR = Path(__file__).parent / "static"


class _Deps:
    """Process-level singletons. Initialized in the lifespan handler."""

    embedder: Embedder
    store: NumpyStore
    registry: ToolRegistry


deps = _Deps()


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    deps.embedder = Embedder()
    deps.store = NumpyStore(INDEX_ROOT, model_name=deps.embedder.model_name)
    deps.registry = ToolRegistry()
    deps.registry.register(RetrieveTool(deps.store, deps.embedder))
    deps.registry.register(CalculatorTool())
    deps.registry.register(ListDocumentsTool(deps.store))
    yield


app = FastAPI(title="agentic-rag", lifespan=lifespan)


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/documents")
def list_documents() -> list[dict]:
    return deps.store.list_documents()


@app.post("/ingest")
def ingest_endpoint(file: UploadFile = File(...)) -> dict:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "only .pdf files are supported")
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = Path(tmp.name)
    try:
        chunks = ingest_pdf(tmp_path)
        if not chunks:
            raise HTTPException(422, "no text extracted (scanned PDF?)")
        embeddings = deps.embedder.encode(c.text for c in chunks)
        deps.store.add(chunks, embeddings)
        return {
            "doc_id": chunks[0].doc_id,
            "chunks": len(chunks),
            "total_chunks": deps.store.count(),
        }
    finally:
        tmp_path.unlink(missing_ok=True)


class AskRequest(BaseModel):
    question: str


@app.post("/ask")
def ask_endpoint(req: AskRequest) -> StreamingResponse:
    """Stream the agent's reasoning trace as Server-Sent Events.

    One SSE `message` event per TraceStep (JSON payload). A final `done`
    event signals the end of the stream.
    """
    if deps.store.count() == 0:
        raise HTTPException(400, "no documents indexed")
    agent = Agent(deps.registry)

    def event_stream():
        try:
            for step in agent.run(req.question):
                payload = json.dumps(step.to_dict(), default=str)
                yield f"data: {payload}\n\n"
        except Exception as e:  # noqa: BLE001
            err = json.dumps({"kind": "error", "content": str(e), "data": {}})
            yield f"data: {err}\n\n"
        yield "event: done\ndata: {}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")
