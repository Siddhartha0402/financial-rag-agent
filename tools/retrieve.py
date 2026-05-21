"""retrieve tool: semantic search over indexed documents."""

from __future__ import annotations

from rag import Embedder, Retriever

from .base import Tool, ToolResult


class RetrieveTool(Tool):
    name = "retrieve"
    description = (
        "Search the indexed financial documents for passages relevant to a "
        "query and return the top matches with their chunk IDs. Call this "
        "whenever the user's question depends on document content. You may "
        "call it multiple times with refined queries if the first results "
        "are unhelpful or off-topic."
    )
    input_schema = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Natural-language search query, focused on a single topic.",
            },
            "k": {
                "type": "integer",
                "minimum": 1,
                "maximum": 15,
                "default": 5,
                "description": "Number of chunks to return (default 5).",
            },
        },
        "required": ["query"],
    }

    def __init__(self, retriever: Retriever, embedder: Embedder) -> None:
        self.retriever = retriever
        self.embedder = embedder

    def run(self, *, query: str, k: int = 5) -> ToolResult:
        q_emb = self.embedder.encode_one(query)
        hits = self.retriever.search(q_emb, k=k)
        if not hits:
            return ToolResult(
                ok=True,
                content="No documents indexed yet — nothing to search.",
                data={"hits": [], "query": query},
            )

        lines = [f"Top {len(hits)} chunks for query: {query!r}"]
        for h in hits:
            snippet = h.chunk.text.strip().replace("\n", " ")
            lines.append(
                f"\n[{h.chunk.id}]  page {h.chunk.page}  score={h.score:.3f}\n"
                f"{snippet}"
            )

        return ToolResult(
            ok=True,
            content="\n".join(lines),
            data={
                "query": query,
                "hits": [
                    {
                        "id": h.chunk.id,
                        "doc_id": h.chunk.doc_id,
                        "page": h.chunk.page,
                        "score": h.score,
                        "text": h.chunk.text,
                    }
                    for h in hits
                ],
            },
        )
