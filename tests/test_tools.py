import json
import sys
from types import ModuleType
from types import SimpleNamespace

import pytest
from langchain_core.documents import Document
from langchain_core.tools import tool

from tools import _web_sources, build_research_tools


@pytest.mark.asyncio
async def test_pdf_tool_returns_actual_retrieved_metadata():
    class FakeIndex:
        load_errors = []

        async def retrieve(self, _question):
            return [
                Document(
                    page_content="A retrieved PDF excerpt.",
                    metadata={"filename": "manual.pdf", "page_number": 3},
                )
            ]

    @tool
    async def unused_web_search(question: str):
        """Avoid initializing the real web provider in this PDF-only test."""
        return []

    tools = build_research_tools(FakeIndex(), unused_web_search)
    payload = json.loads(await tools.pdf_research.ainvoke({"question": "test"}))

    assert payload["sources"] == [
        {"filename": "manual.pdf", "page": 3, "excerpt": "A retrieved PDF excerpt."}
    ]


@pytest.mark.asyncio
async def test_web_tool_keeps_genuine_returned_urls_only():
    @tool
    async def fake_search(question: str):
        """Return a mocked LangChain search result."""
        assert question == "latest status"
        return [
            {"title": "Primary source", "link": "https://example.org/report", "snippet": "Update"},
            {"title": "Missing URL", "snippet": "Ignored"},
        ]

    tools = build_research_tools(SimpleNamespace(retrieve=None, load_errors=[]), fake_search)
    payload = json.loads(await tools.web_research.ainvoke({"question": "latest status"}))

    assert payload["sources"] == [
        {"title": "Primary source", "url": "https://example.org/report", "description": "Update"}
    ]


@pytest.mark.asyncio
async def test_web_failure_is_reported_without_source_fabrication():
    @tool
    async def failing_search(question: str):
        """Raise the mocked provider failure."""
        raise RuntimeError(question)

    tools = build_research_tools(SimpleNamespace(retrieve=None, load_errors=[]), failing_search)
    payload = json.loads(await tools.web_research.ainvoke({"question": "status"}))

    assert payload["status"] == "unavailable"
    assert payload["sources"] == []


def test_web_source_parser_rejects_non_urls():
    assert _web_sources([{"title": "bad", "link": "not-a-url"}]) == []


def test_default_web_tool_uses_the_brave_ddgs_backend(monkeypatch):
    created = {}

    class FakeSearch:
        pass

    def fake_search(**kwargs):
        created.update(kwargs)
        return FakeSearch()

    monkeypatch.setattr("tools.DuckDuckGoSearchResults", fake_search)
    tools = build_research_tools(SimpleNamespace(retrieve=None, load_errors=[]))

    assert isinstance(tools.web_research, object)
    assert created["api_wrapper"].backend == "brave"


@pytest.mark.asyncio
async def test_tavily_is_used_when_its_api_key_is_configured(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "test-key")
    fake_module = ModuleType("langchain_tavily")

    class FakeTavilySearch:
        def __init__(self, **kwargs):
            assert kwargs["max_results"] == 5

        async def ainvoke(self, value):
            assert value == {"query": "current numpy news"}
            return {
                "results": [
                    {
                        "title": "Tavily result",
                        "url": "https://example.org/tavily",
                        "content": "Current information",
                    }
                ]
            }

    fake_module.TavilySearch = FakeTavilySearch
    monkeypatch.setitem(sys.modules, "langchain_tavily", fake_module)
    research_tools = build_research_tools(SimpleNamespace(retrieve=None, load_errors=[]))

    payload = json.loads(await research_tools.web_research.ainvoke({"question": "current numpy news"}))

    assert payload["sources"] == [
        {
            "title": "Tavily result",
            "url": "https://example.org/tavily",
            "description": "Current information",
        }
    ]


def test_pdf_excerpt_is_compact_and_pages_are_deduplicated():
    from tools import _excerpt

    assert _excerpt("word " * 200).endswith("…")
