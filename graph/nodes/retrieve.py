from typing import Any, Dict

from langchain_core.documents import Document

from graph.state import GraphState
from ingestion import retriever


def _text_only(doc: Document) -> Document:
    """Drop Unstructured metadata. orig_elements alone is the whole page."""
    source = doc.metadata.get("url") or doc.metadata.get("source")
    metadata = {"source": source} if source else {}
    return Document(page_content=doc.page_content, metadata=metadata)


def retrieve(state: GraphState) -> Dict[str, Any]:
    print("---RETRIEVE---")
    question = state["question"]

    documents = [_text_only(doc) for doc in retriever.invoke(question)]
    return {"documents": documents, "question": question}
