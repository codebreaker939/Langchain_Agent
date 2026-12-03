from pathlib import Path

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import tool

import langchain_agent
from config import Settings
from langchain_agent import ResearchResult, answer_question, format_research_result
from tools import ResearchTools


class FakeAgent:
    async def ainvoke(self, request):
        prompt = request["messages"][0]["content"]
        assert "[PDF-1]" in prompt
        assert "[WEB-1]" in prompt
        return {"messages": [AIMessage(content="Combined evidence [PDF-1] and [WEB-1].")]}


@pytest.mark.asyncio
async def test_both_research_paths_run_before_the_agent():
    calls = []

    @tool
    async def pdf_research(question: str):
        """Return PDF evidence."""
        calls.append(("pdf", question))
        return '{"status":"ok","sources":[{"filename":"guide.pdf","page":1,"excerpt":"PDF fact"}],"detail":""}'

    @tool
    async def web_research(question: str):
        """Return web evidence."""
        calls.append(("web", question))
        return '{"status":"ok","sources":[{"title":"Report","url":"https://example.org/report","description":"Web fact"}],"detail":""}'

    result = await answer_question(
        "What happened?",
        settings=Settings("key", "openai/gpt-oss-20b", Path("pdfs"), "model"),
        tools=ResearchTools(pdf_research, web_research),
        agent=FakeAgent(),
    )

    assert sorted(calls) == [("pdf", "What happened?"), ("web", "What happened?")]
    assert result.pdf_sources[0]["filename"] == "guide.pdf"
    assert result.web_sources[0]["url"] == "https://example.org/report"
    assert "[PDF-1]" in result.answer and "[WEB-1]" in result.answer


def test_terminal_format_has_three_sections_and_only_tool_sources():
    output = format_research_result(
        ResearchResult(
            answer="Evidence-backed answer [PDF-1].",
            pdf_sources=[{"filename": "guide.pdf", "page": 2, "excerpt": "Excerpt"}],
            web_sources=[{"title": "Report", "url": "https://example.org", "description": "Finding"}],
            pdf_detail="",
            web_detail="",
        )
    )

    assert "### Answer" in output
    assert "### PDF Sources" in output
    assert "### Web Sources" in output
    assert "guide.pdf, page 2" in output
    assert "https://example.org" in output


@pytest.mark.asyncio
async def test_terminal_main_starts_and_prints_expected_format(monkeypatch, capsys):
    async def fake_answer(_question):
        return ResearchResult("Answer", [], [], "No relevant PDF evidence was found.", "")

    monkeypatch.setattr("builtins.input", lambda _prompt: "question")
    monkeypatch.setattr(langchain_agent, "answer_question", fake_answer)
    await langchain_agent.main()

    output = capsys.readouterr().out
    assert "### Answer" in output
    assert "### PDF Sources" in output
    assert "### Web Sources" in output


@pytest.mark.asyncio
async def test_model_failure_keeps_tool_evidence_in_the_output():
    @tool
    async def pdf_research(question: str):
        """Return PDF evidence."""
        return '{"status":"ok","sources":[{"filename":"guide.pdf","page":1,"excerpt":"PDF fact"}],"detail":""}'

    @tool
    async def web_research(question: str):
        """Return unavailable web status."""
        return '{"status":"unavailable","sources":[],"detail":"Web unavailable."}'

    class FailingAgent:
        async def ainvoke(self, _request):
            raise ConnectionError("offline")

    result = await answer_question(
        "What happened?",
        settings=Settings("key", "openai/gpt-oss-20b", Path("pdfs"), "model"),
        tools=ResearchTools(pdf_research, web_research),
        agent=FailingAgent(),
    )

    assert "unavailable" in result.answer
    assert result.pdf_sources[0]["filename"] == "guide.pdf"


def test_application_does_not_import_prohibited_frameworks_or_clients():
    root = Path(__file__).resolve().parents[1]
    for source_file in root.glob("*.py"):
        source = source_file.read_text()
        assert "from pydantic import" not in source
        assert "import pydantic" not in source
        assert "pydantic_ai" not in source
        assert "from groq import" not in source
        assert "import groq" not in source
        assert "PdfReader" not in source
