"""Material search relevance checks against a freshly strict-built site over HTTP."""

from __future__ import annotations

import functools
import json
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
from threading import Thread

import pytest

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"


@dataclass(frozen=True)
class SearchExpectation:
    query: str
    pattern: str
    min_rank: int  # 1-based; pattern must match in hits[min_rank-1] (inclusive top slice)


SEARCH_CASES: tuple[SearchExpectation, ...] = (
    SearchExpectation("postgis raster indexing", r"postgis-raster-indexing", 1),
    SearchExpectation("slow spatial query", r"postgis-geometry-indexing", 1),
    SearchExpectation("repair parquet", r"parqonaut|PARQONAUT", 3),
    SearchExpectation("redis midi", r"redis-midi-music", 3),
    SearchExpectation("geoparquet polars", r"geoparquet-with-polars", 3),
    SearchExpectation("watershed elevation", r"postgis-raster-vector-workflows", 3),
    SearchExpectation("rke2 raspberry pi", r"rke2-raspberry-pi", 3),
    SearchExpectation("postgis webgl", r"postgis-webgl-art", 3),
    SearchExpectation("PARQONAUT", r"parqonaut|PARQONAUT", 1),
)


def _fresh_strict_site() -> None:
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "generate_portfolio.py")],
        cwd=ROOT,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "validate_projects.py")],
        cwd=ROOT,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        [sys.executable, "-m", "mkdocs", "build", "--clean", "--strict"],
        cwd=ROOT,
        check=True,
        capture_output=True,
    )


@pytest.fixture(scope="module")
def http_server() -> str:
    _fresh_strict_site()
    handler = functools.partial(SimpleHTTPRequestHandler, directory=str(SITE))
    httpd = ThreadingHTTPServer(("127.0.0.1", 18765), handler)
    thread = Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    time.sleep(0.4)
    yield "http://127.0.0.1:18765"
    httpd.shutdown()


def _playwright():
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        pytest.skip("playwright not installed")
    return sync_playwright


def collect_hits(base: str, query: str) -> list[str]:
    sync_playwright = _playwright()
    hits: list[str] = []
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1280, "height": 800})
        try:
            with page.expect_response(
                lambda r: "search_index.json" in r.url and r.ok, timeout=8000
            ):
                page.goto(f"{base}/index.html", wait_until="networkidle")
        except Exception:
            page.goto(f"{base}/index.html", wait_until="networkidle")
        page.wait_for_timeout(500)
        page.locator("#__search").evaluate(
            "el => { el.checked = true; el.dispatchEvent(new Event('change', { bubbles: true })); }"
        )
        search = page.locator(".md-search__input")
        search.fill(query, force=True)
        search.dispatch_event("input")
        page.wait_for_timeout(3500)
        links = page.locator(".md-search-result__link")
        count = links.count()
        for i in range(min(count, 12)):
            href = links.nth(i).get_attribute("href") or ""
            href = re.sub(r"^https?://[^/]+", "", href)
            path = href.split("#")[0].split("?")[0]
            if path in {"/", "./", ""}:
                path = "/index.html"
            if path and path not in hits:
                hits.append(path)
        browser.close()
    return hits[:5]


def _assert_rank(hits: list[str], pattern: str, min_rank: int) -> None:
    slice_ = hits[: min(min_rank, len(hits))]
    joined = " ".join(slice_)
    assert re.search(pattern, joined, re.I), (
        f"pattern {pattern!r} not in top {min_rank}: {hits!r}"
    )


@pytest.mark.parametrize("case", SEARCH_CASES, ids=lambda c: c.query)
def test_search_ranking(http_server: str, case: SearchExpectation) -> None:
    hits = collect_hits(http_server, case.query)
    assert hits, f"no results for {case.query!r}"
    _assert_rank(hits, case.pattern, case.min_rank)


@pytest.mark.parametrize(
    "case",
    [c for c in SEARCH_CASES if c.min_rank == 1],
    ids=lambda c: c.query,
)
def test_search_first_place(http_server: str, case: SearchExpectation) -> None:
    hits = collect_hits(http_server, case.query)
    assert hits, f"no results for {case.query!r}"
    assert re.search(case.pattern, hits[0], re.I), f"first hit for {case.query!r}: {hits!r}"


@pytest.mark.parametrize(
    "case",
    [c for c in SEARCH_CASES if c.min_rank <= 3],
    ids=lambda c: c.query,
)
def test_search_top_three(http_server: str, case: SearchExpectation) -> None:
    hits = collect_hits(http_server, case.query)
    _assert_rank(hits, case.pattern, 3)


@pytest.mark.parametrize("case", SEARCH_CASES, ids=lambda c: f"{c.query}-top5")
def test_search_top_five(http_server: str, case: SearchExpectation) -> None:
    hits = collect_hits(http_server, case.query)
    _assert_rank(hits, case.pattern, min(5, case.min_rank))
    if len(hits) >= 3:
        _assert_rank(hits, case.pattern, 3)


def test_search_index_size_reasonable() -> None:
    if not SITE.is_dir():
        _fresh_strict_site()
    data = json.loads((SITE / "search" / "search_index.json").read_text(encoding="utf-8"))
    assert len(data.get("docs", [])) > 100