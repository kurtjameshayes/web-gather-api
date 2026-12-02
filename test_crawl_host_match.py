"""Browser crawls compare host identity with the raw netloc, not a normalized host."""
from __future__ import annotations

import sys
import types
from unittest.mock import AsyncMock, MagicMock

import pytest

import core


START = "http://Example.com/start"
LINKS = [
    "http://example.com/lower",
    "http://Example.com:80/explicit-port",
    "http://user:pass@Example.com/creds",
    "https://Example.com/scheme",
    "http://Example.com.evil.com/suffix",
    "http://evil.com/other",
    "http://Example.com/ok",
    "http://Example.com/ok?q=1",
]
FETCHED = [
    START,
    "https://Example.com/scheme",
    "http://Example.com/ok",
]


def _links_for(url: str):
    if url == START:
        return list(LINKS)
    return []


def _text_or_links(script: str, current: list[str]):
    if "a[href]" in script:
        return _links_for(current[-1] if current else "")
    if "navigation" in script or "responseStatus" in script:
        return 200
    return "Page body"


class _AsyncCM:
    def __init__(self, value):
        self._value = value

    async def __aenter__(self):
        return self._value

    async def __aexit__(self, exc_type, exc, tb):
        return False


def test_playwright_follows_only_exact_netloc() -> None:
    fetched: list[str] = []
    page = MagicMock()
    page.goto = AsyncMock(side_effect=lambda url, **kwargs: fetched.append(url) or _response())
    page.title = AsyncMock(return_value="Title")
    page.evaluate = AsyncMock(side_effect=lambda script: _text_or_links(script, fetched))

    context = MagicMock()
    context.new_page = AsyncMock(return_value=page)
    browser = MagicMock()
    browser.new_context = AsyncMock(return_value=context)
    browser.close = AsyncMock()
    playwright = MagicMock()
    playwright.chromium.launch = AsyncMock(return_value=browser)

    module = types.ModuleType("playwright.async_api")
    module.async_playwright = lambda: _AsyncCM(playwright)
    parent = types.ModuleType("playwright")
    sys.modules["playwright"] = parent
    sys.modules["playwright.async_api"] = module

    pages = core.playwright_crawl(START, depth=2, breadth=10)

    assert [page["url"] for page in pages] == FETCHED
    assert fetched == FETCHED
    browser.close.assert_awaited()


def test_puppeteer_follows_only_exact_netloc() -> None:
    fetched: list[str] = []
    page = MagicMock()
    page.setUserAgent = AsyncMock()
    page.goto = AsyncMock(side_effect=lambda url, options=None: fetched.append(url) or _response())
    page.title = AsyncMock(return_value="Title")
    page.evaluate = AsyncMock(side_effect=lambda script: _text_or_links(script, fetched))
    browser = MagicMock()
    browser.newPage = AsyncMock(return_value=page)
    browser.close = AsyncMock()
    core.pyppeteer.launch = AsyncMock(return_value=browser)

    pages = core.puppeteer_crawl(START, depth=2, breadth=10)

    assert [page["url"] for page in pages] == FETCHED
    assert fetched == FETCHED
    browser.close.assert_awaited()


def test_selenium_follows_only_exact_netloc() -> None:
    fetched: list[str] = []
    driver = MagicMock()
    driver.title = "Title"
    driver.get = MagicMock(side_effect=fetched.append)
    driver.execute_script = MagicMock(side_effect=lambda script: _text_or_links(script, fetched))
    driver.quit = MagicMock()

    selenium = types.ModuleType("selenium")
    webdriver = types.ModuleType("selenium.webdriver")
    chrome = types.ModuleType("selenium.webdriver.chrome")
    options_mod = types.ModuleType("selenium.webdriver.chrome.options")

    class _Options:
        def add_argument(self, *_args, **_kwargs):
            return None

    options_mod.Options = _Options
    webdriver.Chrome = MagicMock(return_value=driver)
    webdriver.chrome = chrome
    chrome.options = options_mod
    selenium.webdriver = webdriver
    sys.modules["selenium"] = selenium
    sys.modules["selenium.webdriver"] = webdriver
    sys.modules["selenium.webdriver.chrome"] = chrome
    sys.modules["selenium.webdriver.chrome.options"] = options_mod

    pages = core.selenium_crawl(START, depth=2, breadth=10)

    assert [page["url"] for page in pages] == FETCHED
    assert fetched == FETCHED
    driver.quit.assert_called_once()


def _response():
    response = MagicMock()
    response.status = 200
    return response
