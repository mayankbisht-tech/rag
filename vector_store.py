from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from typing import List
from embeddings import get_embeddings
from config import CHROMA_PATH


def get_vector_store(collection_name: str = "arbitrage_knowledge") -> Chroma:
    return Chroma(
        collection_name=collection_name,
        embedding_function=get_embeddings(),
        persist_directory=CHROMA_PATH
    )


def add_documents(docs: List[Document], collection_name: str = "arbitrage_knowledge"):
    store = get_vector_store(collection_name)
    store.add_documents(docs)
    return store


def similarity_search(query: str, k: int = 4, collection_name: str = "arbitrage_knowledge") -> List[Document]:
    store = get_vector_store(collection_name)
    return store.similarity_search(query, k=k)


def similarity_search_with_score(query: str, k: int = 4, collection_name: str = "arbitrage_knowledge"):
    store = get_vector_store(collection_name)
    return store.similarity_search_with_score(query, k=k)
