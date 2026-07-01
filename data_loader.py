from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader, TextLoader, CSVLoader
from langchain_community.document_loaders import JSONLoader
from langchain_core.documents import Document
from typing import List
from chunking import chunk_documents
from vector_store import add_documents


LOADERS = {
    ".pdf": PyPDFLoader,
    ".txt": TextLoader,
    ".csv": CSVLoader,
}


def load_file(path: str) -> List[Document]:
    ext = Path(path).suffix.lower()
    if ext not in LOADERS:
        raise ValueError(f"Unsupported file type: {ext}")
    loader = LOADERS[ext](path)
    return loader.load()


def load_and_index(path: str, collection_name: str = "arbitrage_knowledge"):
    docs = load_file(path)
    chunks = chunk_documents(docs)
    add_documents(chunks, collection_name)
    return len(chunks)
