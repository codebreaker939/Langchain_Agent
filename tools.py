"""LangChain tools for independent PDF and live-web research."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, TypedDict

from langchain_community.tools import DuckDuckGoSearchResults
from langchain_community.utilities import DuckDuckGoSearchAPIWrapper
from langchain_core.tools import BaseTool, tool

from indexer import PDFIndex


class PDFSource(TypedDict):
    filename: str
    page: int
    excerpt: str


class WebSource(TypedDict):
    title: str
    url: str
    description: str


class ResearchPayload(TypedDict):
    status: str
    sources: list[PDFSource] | list[WebSource]
    detail: str


def _web_sources(results: Any) -> list[WebSource]:
    """Keep only URLs and metadata returned by the LangChain search tool."""
    if isinstance(results, dict):
        results = results.get("results", [])
    if not isinstance(results, list):
        return []
    sources: list[WebSource] = []
    for result in results:
        if not isinstance(result, dict):
            continue
        url = result.get("link") or result.get("url") or result.get("href")
        if not isinstance(url, str) or not url.startswith(("https://", "http://")):
            continue
        sources.append(
            {
                "title": str(result.get("title") or "Untitled result"),
                "url": url,
                "description": str(
                    result.get("snippet") or result.get("body") or result.get("content") or ""
                ),
            }
        )
    return sources


def _excerpt(text: str, limit: int = 420) -> str:
    """Format a retrieved chunk compactly without changing retrieval behavior."""
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    return compact[:limit].rsplit(" ", 1)[0] + "…"


@dataclass
class ResearchTools:
    pdf_research: BaseTool
    web_research: BaseTool


def build_research_tools(pdf_index: PDFIndex, search: BaseTool | None = None) -> ResearchTools:
    """Build two LangChain tools around the shared PDF index and web search tool."""
    use_tavily = search is None and bool(os.getenv("TAVILY_API_KEY"))
    if search is not None:
        web_search = search
    elif use_tavily:
        from langchain_tavily import TavilySearch

        web_search = TavilySearch(max_results=5, topic="general", search_depth="basic")
    else:
        web_search = DuckDuckGoSearchResults(
            # DDGS v9 uses named engines. Brave is a reliable no-key text-search backend.
            api_wrapper=DuckDuckGoSearchAPIWrapper(backend="brave", max_results=5),
            output_format="list",
            num_results=5,
        )

    @tool("pdf_research")
    async def pdf_research(question: str) -> str:
        """Retrieve semantically relevant excerpts from configured local PDF documents."""
        documents = await pdf_index.retrieve(question)
        sources: list[PDFSource] = []
        seen_pages: set[tuple[str, int]] = set()
        for document in documents:
            filename = document.metadata.get("filename")
            page = document.metadata.get("page_number")
            if not filename or not page:
                continue
            key = (str(filename), int(page))
            if key in seen_pages:
                continue
            seen_pages.add(key)
            sources.append(
                {
                    "filename": str(filename),
                    "page": int(page),
                    "excerpt": _excerpt(document.page_content),
                }
            )
        detail = ""
        if not sources:
            detail = "No relevant PDF evidence was found."
        if pdf_index.load_errors:
            detail = (detail + " " if detail else "") + "Unreadable PDFs: " + ", ".join(
                pdf_index.load_errors
            )
        return json.dumps({"status": "ok", "sources": sources, "detail": detail})

    @tool("web_research")
    async def web_research(question: str) -> str:
        """Search the live web and return only source metadata returned by the search provider."""
        try:
            query = {"query": question} if use_tavily else question
            results = await web_search.ainvoke(query)
            sources = _web_sources(results)
            return json.dumps(
                {
                    "status": "ok",
                    "sources": sources,
                    "detail": "" if sources else "The web search returned no usable results.",
                }
            )
        except Exception as error:
            return json.dumps(
                {
                    "status": "unavailable",
                    "sources": [],
                    "detail": (
                        "Live web search was unavailable "
                        f"({type(error).__name__}). Check internet access and DDGS availability."
                    ),
                }
            )

    return ResearchTools(pdf_research=pdf_research, web_research=web_research)
