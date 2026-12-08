"""Crawl and PDF text shaping used by gather, ingest, and crawl.

These helpers decide which Firecrawl fields become stored policy text.
A wrong field or a dropped page changes every later compliance run.
"""
from __future__ import annotations

import sys
from unittest.mock import MagicMock

import pytest

sys.modules.setdefault("sentence_transformers", MagicMock())

import core


class _CrawlJob:
    def __init__(self, data, web):
        self.data = data
        self.web = web


class _SearchData:
    def __init__(self, web):
        self.web = web


class _Meta:
    def __init__(self, url: str = "", title: str = "", markdown: str = "") -> None:
        self.url = url
        self.title = title
        self.markdown = markdown


class _Doc:
    def __init__(self, **kwargs: object) -> None:
        for key, value in kwargs.items():
            setattr(self, key, value)


def test_normalize_results_prefers_data_list_over_web_and_dict_keys() -> None:
    data_pages = [{"url": "https://example.com/data"}]
    web_pages = [{"url": "https://example.com/web"}]
    # An empty crawl payload wins even when search results are present.
    assert core.normalize_results(_CrawlJob([], web_pages)) == []
    assert core.normalize_results(_CrawlJob(data_pages, web_pages)) is data_pages

    # data that is not a list falls through to .web, including an empty list.
    assert core.normalize_results(_CrawlJob(None, web_pages)) == web_pages
    assert core.normalize_results(_SearchData([])) == []
    assert core.normalize_results(_SearchData(None)) == []

    results = [{"url": "https://example.com/results"}]
    pages = [{"url": "https://example.com/pages"}]
    assert core.normalize_results({"data": data_pages, "results": results, "pages": pages}) is data_pages
    assert core.normalize_results({"results": results, "pages": pages}) is results
    assert core.normalize_results({"pages": pages}) is pages
    assert core.normalize_results(web_pages) is web_pages
    assert core.normalize_results({}) == []
    assert core.normalize_results(None) == []
    assert core.normalize_results("https://example.com") == []

    # A present but unsized data value is not replaced by results.
    with pytest.raises(TypeError):
        core.normalize_results({"data": 5, "results": results})


def test_get_page_attr_uses_default_for_missing_and_falsy_values() -> None:
    page = _Doc(url="https://example.com/policy", title="", markdown=None, score=0)

    assert core.get_page_attr(page, "url") == "https://example.com/policy"
    assert core.get_page_attr(page, "title", "untitled") == "untitled"
    assert core.get_page_attr(page, "markdown", "fallback") == "fallback"
    assert core.get_page_attr(page, "score", "fallback") == "fallback"
    assert core.get_page_attr(page, "missing", "fallback") == "fallback"
    assert core.get_page_attr({"url": ""}, "url", "fallback") == "fallback"
    assert core.get_page_attr({"url": "https://example.com/dict"}, "url") == "https://example.com/dict"
    assert core.get_page_attr(5, "url", "fallback") == "fallback"


def test_combine_pages_reads_body_from_the_document_not_metadata() -> None:
    metadata = _Meta(
        url="https://example.com/from-meta",
        title="Meta Title",
        markdown="metadata body that must not be stored",
    )
    doc = _Doc(
        metadata=metadata,
        url="https://example.com/direct",
        title="Direct Title",
        markdown="We collect personal information.",
        html="<p>html body</p>",
        raw_html="<html>raw</html>",
        summary="summary body",
    )

    combined = core.combine_pages([doc])

    assert combined == "Meta Title | Source: https://example.com/from-meta\nWe collect personal information."
    assert "Direct Title" not in combined
    assert "metadata body" not in combined
    assert "<p>html body</p>" not in combined


def test_combine_pages_field_priority_and_skipped_pages() -> None:
    whitespace_markdown = _Doc(
        metadata=None,
        url="https://example.com/spaces",
        title="Spaces",
        markdown="  ",
        html="<p>real html</p>",
        raw_html="",
        summary="",
    )
    html_page = {
        "url": "https://example.com/html",
        "title": "",
        "markdown": "",
        "html": "<p>Keep the html.</p>",
        "raw_html": "<html>raw</html>",
        "summary": "summary",
    }
    raw_page = {
        "url": "https://example.com/raw",
        "raw_html": "<html>Keep the raw html.</html>",
        "summary": "summary",
    }
    summary_page = {"url": "https://example.com/summary", "summary": "Keep the summary."}
    empty_page = {"url": "https://example.com/empty", "markdown": "", "html": None, "title": "Dropped"}

    combined = core.combine_pages([whitespace_markdown, empty_page, html_page, raw_page, summary_page])

    assert combined == "\n\n".join(
        [
            "Spaces | Source: https://example.com/spaces",
            "Source: https://example.com/html\n<p>Keep the html.</p>",
            "Source: https://example.com/raw\n<html>Keep the raw html.</html>",
            "Source: https://example.com/summary\nKeep the summary.",
        ]
    )
    assert "real html" not in combined
    assert "Dropped" not in combined
    assert "<html>raw</html>" not in combined
    assert core.combine_pages([]) == ""


def test_combine_pdf_pages_keeps_page_numbers_and_skips_blank_text() -> None:
    combined = core.combine_pdf_pages(
        [
            {"page_number": 0, "text": "Cover"},
            {"text": "   "},
            {"page_number": 2, "text": ""},
            {"page_number": 4, "text": "Right to delete."},
            {"text": "No number."},
        ],
        "https://example.com/statute.pdf",
    )

    assert combined == "\n\n".join(
        [
            "Page 0 | Source: https://example.com/statute.pdf\nCover",
            "Page ? | Source: https://example.com/statute.pdf\n   ",
            "Page 4 | Source: https://example.com/statute.pdf\nRight to delete.",
            "Page ? | Source: https://example.com/statute.pdf\nNo number.",
        ]
    )
    assert core.combine_pdf_pages([], "https://example.com/statute.pdf") == ""


class _PdfPage:
    def __init__(self, text: object) -> None:
        self._text = text

    def extract_text(self) -> object:
        return self._text


class _PdfReader:
    def __init__(self, stream: object) -> None:
        payload = stream.read()
        assert payload == b"%PDF-test"
        self.pages = [
            _PdfPage(None),
            _PdfPage("  \n  "),
            _PdfPage("  Section 1798.100 applies.  "),
        ]


class _BrokenPdfReader:
    def __init__(self, stream: object) -> None:
        raise ValueError("bad pdf")


def test_extract_text_from_pdf_skips_blank_pages_and_keeps_original_numbers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(core, "PdfReader", _PdfReader)

    pages = core.extract_text_from_pdf(b"%PDF-test")

    assert pages == [{"page_number": 3, "text": "Section 1798.100 applies."}]


def test_extract_text_from_pdf_reraises_reader_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(core, "PdfReader", _BrokenPdfReader)

    with pytest.raises(ValueError, match="bad pdf"):
        core.extract_text_from_pdf(b"%PDF-test")
