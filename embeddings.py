from langchain_google_genai import GoogleGenerativeAIEmbeddings
from config import EMBEDDING_MODEL


def get_embeddings():
    return GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)


def embed_texts(texts: list[str]) -> list[list[float]]:
    embedder = get_embeddings()
    return embedder.embed_documents(texts)


def embed_query(query: str) -> list[float]:
    embedder = get_embeddings()
    return embedder.embed_query(query)
