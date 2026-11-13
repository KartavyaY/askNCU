"""Run the page's pure helpers (web/lib.js) in node: Markdown safety and SSE parsing."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
NODE = shutil.which("node")

pytestmark = pytest.mark.skipif(NODE is None, reason="node is not installed")


@pytest.fixture(scope="module")
def results() -> dict:
    out = subprocess.run(
        [NODE, str(Path(__file__).parent / "js" / "lib_cases.js"), str(ROOT / "web/lib.js")],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    return json.loads(out.stdout)


def test_html_in_answers_is_escaped(results):
    assert "<img" not in results["img"]
    assert "&lt;img" in results["img"]
    assert results["boldTag"] == "<p><strong>&lt;b&gt;x&lt;/b&gt;</strong></p>"
    cell = results["tableCell"]
    assert "<script>" not in cell
    assert "&quot;q&quot; &lt;script&gt;" in cell
    assert 'class="cite"' in cell  # citations work inside table cells


def test_only_verified_citations_become_chips(results):
    html = results["cites"]
    assert html.count('class="cite"') == 1
    assert 'data-target="m1-src-1"' in html
    assert "[3]" not in html and ">3<" not in html  # unverified marker dropped
    assert "[2024]" in html  # a year is text, not a citation


def test_lists(results):
    assert results["olBlank"] == "<ol><li>one</li><li>two</li><li>three</li></ol>"
    assert results["olStart"].startswith('<ol start="3">')
    assert results["continuation"] == "<ul><li>first more text</li><li>second</li></ul>"


def test_no_links_or_images(results):
    assert "<a" not in results["link"] and "<img" not in results["link"]


def test_sse_parsing(results):
    assert results["sseSplit"] == [{"type": "delta", "text": "a"}, {"type": "done"}]
    assert results["sseCrlf"] == [{"type": "a"}, {"type": "b"}]
    assert results["sseNoTrailing"] == [{"type": "delta", "text": "x"}, {"type": "done"}]
    assert results["sseNull"] == [{"type": "done"}]
