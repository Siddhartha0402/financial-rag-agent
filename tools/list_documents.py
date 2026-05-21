"""list_documents tool: report what's currently indexed."""

from __future__ import annotations

from rag import Retriever

from .base import Tool, ToolResult


class ListDocumentsTool(Tool):
    name = "list_documents"
    description = (
        "List every document currently indexed in the knowledge base, with "
        "doc_id, source path, page range, and chunk count. Use this to "
        "decide whether a document is available before retrieving from it, "
        "or when the user asks what's in the index."
    )
    input_schema = {"type": "object", "properties": {}}

    def __init__(self, retriever: Retriever) -> None:
        self.retriever = retriever

    def run(self) -> ToolResult:
        docs = self.retriever.list_documents()
        if not docs:
            return ToolResult(
                ok=True,
                content="No documents indexed.",
                data={"documents": []},
            )
        lines = [f"{len(docs)} document(s) indexed:"]
        for d in docs:
            pages = d["pages"]
            page_range = f"{pages[0]}-{pages[-1]}" if pages else "?"
            lines.append(
                f"- {d['doc_id']}  ({d['chunks']} chunks, pages {page_range})  [{d['path']}]"
            )
        return ToolResult(
            ok=True,
            content="\n".join(lines),
            data={"documents": docs},
        )
