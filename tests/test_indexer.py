from pathlib import Path

import pytest
from langchain_core.documents import Document

import indexer
from indexer import PDFIndex, load_pdf_documents


def test_loader_preserves_filename_and_display_page(monkeypatch, tmp_path):
    pdf = tmp_path / "handbook.pdf"
    pdf.write_bytes(b"not parsed because the loader is mocked")
    calls = []

    class Loader:
        def __init__(self, path):
            calls.append(path)

        def load(self):
            return [Document(page_content="Semantic search evidence", metadata={"page": 1})]

    monkeypatch.setattr(indexer, "PyPDFLoader", Loader)
    documents, errors = load_pdf_documents(tmp_path)

    assert calls == [str(pdf)]
    assert errors == []
    assert documents[0].metadata["filename"] == "handbook.pdf"
    assert documents[0].metadata["page_number"] == 2


def test_corrupt_pdf_is_skipped_without_stopping_other_documents(monkeypatch, tmp_path):
    bad = tmp_path / "broken.pdf"
    bad.write_bytes(b"broken")

    class BrokenLoader:
        def __init__(self, _path):
            pass

        def load(self):
            raise ValueError("unreadable")

    monkeypatch.setattr(indexer, "PyPDFLoader", BrokenLoader)
    documents, errors = load_pdf_documents(tmp_path)

    assert documents == []
    assert errors == ["broken.pdf"]


def test_missing_pdf_directory_is_safe(tmp_path):
    documents, errors = load_pdf_documents(tmp_path / "does-not-exist")

    assert documents == []
    assert errors == []


@pytest.mark.asyncio
async def test_retrieval_uses_langchain_similarity_retriever(monkeypatch, tmp_path):
    pdf = tmp_path / "guide.pdf"
    pdf.write_bytes(b"placeholder")
    relevant = Document(
        page_content="The rollout requires semantic retrieval.",
        metadata={"filename": "guide.pdf", "page_number": 1},
    )

    monkeypatch.setattr(indexer, "load_pdf_documents", lambda _dir: ([relevant], []))

    class Retriever:
        async def ainvoke(self, question):
            assert question == "How does retrieval work?"
            return [relevant]

    class VectorStore:
        def as_retriever(self, **kwargs):
            assert kwargs["search_type"] == "similarity_score_threshold"
            assert kwargs["search_kwargs"]["k"] == 4
            return Retriever()

    class FakeFAISS:
        @classmethod
        def from_documents(cls, documents, embeddings):
            assert documents[0].page_content == relevant.page_content
            assert embeddings == "embeddings"
            return VectorStore()

    monkeypatch.setattr(indexer, "FAISS", FakeFAISS)
    pdf_index = PDFIndex(tmp_path, "test", embeddings_factory=lambda: "embeddings")

    matches = await pdf_index.retrieve("How does retrieval work?")

    assert matches == [relevant]
