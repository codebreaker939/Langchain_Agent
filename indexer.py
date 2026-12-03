"""LangChain PDF loading, chunking, embedding, and retrieval."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_pdf_documents(pdf_dir: Path) -> tuple[list[Document], list[str]]:
    """Load every PDF through PyPDFLoader and retain human-readable metadata."""
    if not pdf_dir.is_dir():
        return [], []

    documents: list[Document] = []
    errors: list[str] = []
    for path in sorted(p for p in pdf_dir.iterdir() if p.suffix.lower() == ".pdf"):
        try:
            for document in PyPDFLoader(str(path)).load():
                document.metadata["filename"] = path.name
                # PyPDFLoader's page metadata is zero-based; display pages are one-based.
                document.metadata["page_number"] = int(document.metadata.get("page", 0)) + 1
                documents.append(document)
        except Exception:
            errors.append(path.name)
    return documents, errors


@dataclass
class PDFIndex:
    """An in-process FAISS index rebuilt only when the PDF directory changes."""

    pdf_dir: Path
    embedding_model: str
    embeddings_factory: Callable[[], Embeddings] | None = None
    _fingerprint: tuple[tuple[str, int, int], ...] | None = field(default=None, init=False)
    _retriever: VectorStoreRetriever | None = field(default=None, init=False)
    load_errors: list[str] = field(default_factory=list, init=False)

    def _directory_fingerprint(self) -> tuple[tuple[str, int, int], ...]:
        if not self.pdf_dir.is_dir():
            return ()
        return tuple(
            (path.name, path.stat().st_mtime_ns, path.stat().st_size)
            for path in sorted(self.pdf_dir.iterdir())
            if path.is_file() and path.suffix.lower() == ".pdf"
        )

    def _embeddings(self) -> Embeddings:
        if self.embeddings_factory:
            return self.embeddings_factory()
        return HuggingFaceEmbeddings(model_name=self.embedding_model)

    def ensure_index(self) -> None:
        """Load, split, and embed documents only when their fingerprint changes."""
        fingerprint = self._directory_fingerprint()
        if fingerprint == self._fingerprint:
            return

        documents, self.load_errors = load_pdf_documents(self.pdf_dir)
        self._fingerprint = fingerprint
        self._retriever = None
        if not documents:
            return

        chunks = RecursiveCharacterTextSplitter(
            chunk_size=900, chunk_overlap=150
        ).split_documents(documents)
        if not chunks:
            return

        vectorstore = FAISS.from_documents(chunks, self._embeddings())
        self._retriever = vectorstore.as_retriever(
            search_type="similarity_score_threshold",
            search_kwargs={"k": 4, "score_threshold": 0.35},
        )

    async def retrieve(self, question: str) -> list[Document]:
        """Return semantically relevant chunks through LangChain's retriever API."""
        await asyncio.to_thread(self.ensure_index)
        if self._retriever is None:
            return []
        return await self._retriever.ainvoke(question)
