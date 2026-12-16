from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.embeddings import ZhipuAIEmbeddings

# from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_unstructured import UnstructuredLoader

load_dotenv()

# embeddings = OpenAIEmbeddings()
class BatchedZhipuAIEmbeddings(ZhipuAIEmbeddings):
    """embedding-3 accepts at most 64 inputs per request."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        batch_size = 64
        for start in range(0, len(texts), batch_size):
            vectors.extend(super().embed_documents(texts[start : start + batch_size]))
        return vectors


embeddings = BatchedZhipuAIEmbeddings(model="embedding-3")

urls = [
    "https://lilianweng.github.io/posts/2023-06-23-agent/",
    "https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/",
    "https://lilianweng.github.io/posts/2023-10-25-adv-attack-llm/",
]

docs = [
    UnstructuredLoader(
        web_url=url, chunking_strategy="basic", max_characters=1000000
    ).load()
    for url in urls
]
docs_list = [item for sublist in docs for item in sublist]
for doc in docs_list:
    source = doc.metadata.get("url") or doc.metadata.get("source")
    doc.metadata = {"source": source} if source else {}

text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    chunk_size=250, chunk_overlap=0
)
doc_splits = [
    doc
    for doc in text_splitter.split_documents(docs_list)
    if len(doc.page_content.strip()) >= 100
]

def rebuild_vectorstore() -> Chroma:
    """Replace rag-chroma. from_documents appends, so drop the collection first."""
    existing = Chroma(
        collection_name="rag-chroma",
        persist_directory="./.chroma",
        embedding_function=embeddings,
    )
    existing.delete_collection()
    return Chroma.from_documents(
        documents=doc_splits,
        collection_name="rag-chroma",
        embedding=embeddings,
        persist_directory="./.chroma",
    )


retriever = Chroma(
    collection_name="rag-chroma",
    persist_directory="./.chroma",
    embedding_function=embeddings,
).as_retriever()

if __name__ == "__main__":
    rebuild_vectorstore()