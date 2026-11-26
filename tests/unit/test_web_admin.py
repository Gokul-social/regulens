"""The web admin UI is static files: no data is ever rendered server-side, and
every data call from the page goes through the token-protected /admin API."""

import re
from pathlib import Path

from fastapi.testclient import TestClient

from src.api.main import AppDependencies, create_app
from src.config import Settings

WEB_DIR = Path(__file__).resolve().parents[2] / "src" / "web"


def _client() -> TestClient:
    deps = AppDependencies(
        engine=None, embeddings=None, llm=None, reranker=None, settings=Settings(admin_token="t")
    )
    return TestClient(create_app(deps))


def test_ui_page_served_without_token_and_locked_down():
    with _client() as c:
        r = c.get("/ui")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    csp = r.headers["content-security-policy"]
    assert "default-src 'self'" in csp
    assert "frame-ancestors 'none'" in csp
    assert "unsafe-inline" not in csp
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["referrer-policy"] == "no-referrer"
    assert r.headers["cache-control"] == "no-store"
    assert "ReguLens" in r.text


def test_ui_assets_served():
    with _client() as c:
        js = c.get("/ui/app.js")
        css = c.get("/ui/app.css")
        missing = c.get("/ui/../config.py")
        unknown = c.get("/ui/secret.txt")
    assert js.status_code == 200 and "javascript" in js.headers["content-type"]
    assert css.status_code == 200 and css.headers["content-type"].startswith("text/css")
    assert missing.status_code == 404
    assert unknown.status_code == 404


def test_page_has_no_inline_script_or_style():
    html = (WEB_DIR / "index.html").read_text()
    assert "<script>" not in html and "<style" not in html and " style=" not in html
    assert not re.search(r"\son[a-z]+\s*=", html), "inline event handler"


def test_js_never_builds_html_from_strings():
    js = (WEB_DIR / "app.js").read_text()
    for banned in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval("):
        assert banned not in js, banned


def test_token_kept_only_for_the_tab():
    js = (WEB_DIR / "app.js").read_text()
    assert "localStorage" not in js
    assert "sessionStorage" in js
