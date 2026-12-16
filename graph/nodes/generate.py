from typing import Any, Dict

from graph.chains.generation import generation_chain
from graph.state import GraphState


def generate(state: GraphState) -> Dict[str, Any]:
    print("---GENERATE---")
    question = state["question"]
    documents = state["documents"]
    # Document metadata from Unstructured (especially orig_elements) is huge.
    # The model only needs the text.
    context = "\n\n".join(doc.page_content for doc in documents)

    generation = generation_chain.invoke({"context": context, "question": question})
    attempts = state.get("generation_attempts", 0) + 1
    return {
        "documents": documents,
        "question": question,
        "generation": generation,
        "generation_attempts": attempts,
    }
