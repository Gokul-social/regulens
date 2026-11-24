"""Tests for the corpus manifest and the India Code fetcher. All HTTP goes
through httpx.MockTransport serving recorded fixtures; nothing is live."""

from __future__ import annotations

import copy
import json
from datetime import date
from pathlib import Path

import httpx
import pytest

from src.legal.document import LegalDocument
from src.legal.india_code import (
    USER_AGENT,
    IndiaCodeSection,
    fetch_act_sections,
    make_client,
    write_section_documents,
)
from src.legal.manifest import ManifestEntry, load_manifest

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "indiacode"
BASE = "https://indiacode.test/server/api"
ACT_ID = "AC_CEN_6_0_00035_201929_1608714855550"


def _load(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def _objects(payload: dict) -> list[dict]:
    return payload["_embedded"]["searchResult"]["_embedded"]["objects"]


def _paged(objects: list[dict], total: int, page_size: int) -> httpx.MockTransport:
    """Serve `objects` in pages of `page_size`, reporting `total` elements."""

    def handler(request: httpx.Request) -> httpx.Response:
        page = int(request.url.params.get("page", "0"))
        chunk = objects[page * page_size : (page + 1) * page_size]
        body = {
            "_embedded": {
                "searchResult": {
                    "_embedded": {"objects": chunk},
                    "page": {"number": page, "size": page_size, "totalElements": total},
                }
            }
        }
        return httpx.Response(200, json=body)

    return httpx.MockTransport(handler)


def _seven_sections() -> list[dict]:
    return _objects(_load("code-wages-page0.json")) + _objects(_load("code-wages-page1.json"))[:2]


def _fetch(objects: list[dict], total: int | None = None, page_size: int = 5, **kw):
    client = httpx.Client(transport=_paged(objects, total or len(objects), page_size))
    return fetch_act_sections(client, ACT_ID, base_url=BASE, cache_dir=None, sleep_s=0, **kw)


def _entry(**over) -> ManifestEntry:
    data = dict(
        key="code-wages-2019",
        short_title="Code on Wages 2019",
        source="indiacode",
        act_id=ACT_ID,
        issuer="Parliament of India",
        doc_type="act",
        effective_from=date(2025, 11, 21),
        jurisdiction="central",
        status="final",
        confidence="secondary_only",
        priority=1,
        note="India Code / PDF text not yet spot-checked against the Gazette",
    )
    data.update(over)
    return ManifestEntry(**data)


def test_fetch_pages_until_total():
    sections = _fetch(_seven_sections(), total=7, page_size=5)
    assert [s.order for s in sections] == [1, 2, 3, 4, 5, 6, 7]
    assert [s.section_number for s in sections] == ["1", "2", "3", "4", "5", "6", "7"]


def test_fetch_sorts_numerically_not_lexically():
    objs = _seven_sections()
    # Serve them reversed so the client-side numeric sort has to fix the order.
    sections = _fetch(list(reversed(objs)), total=7, page_size=5)
    assert [s.order for s in sections] == [1, 2, 3, 4, 5, 6, 7]


def test_section_text_is_plain():
    sections = _fetch(_seven_sections())
    for s in sections:
        assert "<span" not in s.text and "<br" not in s.text and "<hr" not in s.text
    # Section 2 (definitions) has many clauses: paragraph breaks must survive.
    assert "\n\n" in sections[1].text
    assert "(a)" in sections[1].text and "&quot;" not in sections[1].text


def test_item_url_uses_indiacode_gov_in():
    sections = _fetch(_seven_sections())
    assert sections[1].item_url == "https://indiacode.gov.in/handle/123456789/539214"
    assert all(s.item_url.startswith("https://indiacode.gov.in/handle/") for s in sections)


def test_omitted_section_skipped():
    sections = _fetch(_objects(_load("code-wages-omitted.json")))
    assert sections == []


def test_request_uses_polite_user_agent_and_query():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=_load("code-wages-omitted.json"))

    client = httpx.Client(transport=httpx.MockTransport(handler))
    fetch_act_sections(client, ACT_ID, base_url=BASE, cache_dir=None, sleep_s=0)
    req = seen[0]
    assert req.headers["user-agent"] == USER_AGENT
    assert f'dc.identifier.act_id:"{ACT_ID}"' in req.url.params["query"]
    assert "dc.identifier.collection:SECTION" in req.url.params["query"]
    assert req.url.params["sort"] == "dc.identifier.order_number,ASC"


def test_cache_written_and_reused(tmp_path):
    calls = {"n": 0}
    objs = _seven_sections()
    inner = _paged(objs, 7, 100)

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return inner.handle_request(request)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    first = fetch_act_sections(client, ACT_ID, base_url=BASE, cache_dir=tmp_path, sleep_s=0)
    assert (tmp_path / ACT_ID / "page-0.json").is_file()
    n_after_first = calls["n"]
    second = fetch_act_sections(client, ACT_ID, base_url=BASE, cache_dir=tmp_path, sleep_s=0)
    assert calls["n"] == n_after_first
    assert second == first


def test_retries_then_succeeds():
    calls = {"n": 0}
    good = _paged(_seven_sections(), 7, 100)

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(503)
        return good.handle_request(request)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    sections = fetch_act_sections(client, ACT_ID, base_url=BASE, cache_dir=None, sleep_s=0)
    assert len(sections) == 7 and calls["n"] == 3


def test_gives_up_after_two_retries():
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(503)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with pytest.raises(httpx.HTTPStatusError):
        fetch_act_sections(client, ACT_ID, base_url=BASE, cache_dir=None, sleep_s=0)
    assert calls["n"] == 3


def test_write_section_documents_fields(tmp_path):
    section = IndiaCodeSection(
        section_number="14",
        order=14,
        heading="Wages for overtime work.",
        text="Where an employee works overtime, wages are twice the rate.",
        item_url="https://indiacode.gov.in/handle/123456789/539227",
    )
    count = write_section_documents(_entry(), [section], tmp_path)
    assert count == 1
    path = tmp_path / "indiacode" / "code-wages-2019" / "s0014.json"
    doc = LegalDocument.model_validate_json(path.read_text(encoding="utf-8"))
    assert doc.doc_id == "code-wages-2019-s14"
    assert doc.title == "Code on Wages 2019, Section 14: Wages for overtime work"
    assert doc.source_url == section.item_url
    assert doc.effective_from == date(2025, 11, 21)
    assert doc.confidence == "secondary_only"
    assert doc.jurisdiction == "central" and doc.status == "final" and doc.doc_type == "act"


def test_write_section_documents_lowercases_lettered_section(tmp_path):
    section = IndiaCodeSection("2A", 3, "Extra.", "text", "https://indiacode.gov.in/handle/1/2")
    write_section_documents(_entry(), [section], tmp_path)
    doc = LegalDocument.model_validate_json(
        (tmp_path / "indiacode" / "code-wages-2019" / "s0003.json").read_text(encoding="utf-8")
    )
    assert doc.doc_id == "code-wages-2019-s2a"


def test_manifest_requires_act_id_for_indiacode():
    with pytest.raises(ValueError):
        _entry(act_id=None)
    assert _entry(source="pdf", act_id=None).act_id is None


def test_manifest_sorted_by_priority(tmp_path):
    entries = load_manifest()
    keys = [(e.priority, e.key) for e in entries]
    assert keys == sorted(keys)
    assert len({e.key for e in entries}) == len(entries)
    assert entries[0].priority == 1

    dup = tmp_path / "m.json"
    row = json.loads(_entry().model_dump_json())
    dup.write_text(json.dumps([row, copy.deepcopy(row)]), encoding="utf-8")
    with pytest.raises(ValueError):
        load_manifest(dup)


def test_manifest_seed_rows():
    by_key = {e.key: e for e in load_manifest()}
    assert len(by_key) == 12
    assert all(e.confidence == "secondary_only" for e in by_key.values())
    assert all(e.note.startswith("India Code / PDF text not yet spot-checked") for e in by_key.values())
    assert all(e.act_id for e in by_key.values() if e.source == "indiacode")
    epf = by_key["epf-ceiling-2026"]
    assert epf.doc_type == "notification" and epf.notification_no == "S.O. 5109(E)"
    old = by_key["it-act-1961"]
    assert old.effective_from == date(1962, 4, 1) and old.effective_to == date(2026, 3, 31)
    assert old.status == "final"
    assert by_key["tn-labour-draft-rules-2022"].jurisdiction == "TN"
    assert by_key["tn-labour-draft-rules-2022"].status == "draft"


def test_user_agent_has_no_email():
    assert USER_AGENT == "ReguLens/0.2 (+https://github.com/Gokul-social/regulens)"
    assert "@" not in USER_AGENT
    client = make_client()
    assert client.headers["user-agent"] == USER_AGENT
    assert not any("@" in v for v in client.headers.values())


def _item_with(**fields) -> dict:
    """First fixture section with some metadata fields replaced (None removes)."""
    item = copy.deepcopy(_seven_sections()[0])
    meta = item["_embedded"]["indexableObject"]["metadata"]
    for key, value in fields.items():
        if value is None:
            meta.pop(key, None)
        else:
            meta[key] = [{"value": value}]
    return item


def _ik(name: str) -> str:
    return "dc.identifier." + name


def test_cache_write_is_atomic_and_leaves_no_temp_files(tmp_path):
    client = httpx.Client(transport=_paged(_seven_sections(), 7, 100))
    fetch_act_sections(client, ACT_ID, base_url=BASE, cache_dir=tmp_path, sleep_s=0)
    assert [p.name for p in (tmp_path / ACT_ID).iterdir()] == ["page-0.json"]


def test_corrupt_cache_is_refetched_and_overwritten(tmp_path):
    cache = tmp_path / ACT_ID / "page-0.json"
    cache.parent.mkdir(parents=True)
    cache.write_text('{"_embedded": {"searchRes', encoding="utf-8")
    client = httpx.Client(transport=_paged(_seven_sections(), 7, 100))
    sections = fetch_act_sections(client, ACT_ID, base_url=BASE, cache_dir=tmp_path, sleep_s=0)
    assert len(sections) == 7
    assert json.loads(cache.read_text(encoding="utf-8"))["_embedded"]


def test_malformed_items_skipped_not_fatal():
    good = _seven_sections()
    bad_order = _item_with(**{_ik("order_number"): "n/a"})
    no_order = _item_with(**{_ik("order_number"): None})
    no_number = _item_with(**{_ik("section_number"): None})
    sections = _fetch([bad_order, no_order, no_number, *good])
    assert [s.order for s in sections] == [1, 2, 3, 4, 5, 6, 7]


def test_omitted_variants_skipped_but_long_text_kept():
    note = _ik("section_page_note")
    variants = ["[Omitted by Act 12 of 2020.]", "Omitted.", "<p>[ Omitted ]</p>"]
    items = [_item_with(**{note: v, _ik("order_number"): str(100 + i)}) for i, v in enumerate(variants)]
    long_body = "Omitted persons shall nevertheless comply. " + "Clause text. " * 40
    kept = _item_with(**{note: long_body, _ik("order_number"): "200"})
    sections = _fetch(items + [kept])
    assert [s.order for s in sections] == [200]


def test_duplicate_section_numbers_get_order_suffix(tmp_path):
    sections = [
        IndiaCodeSection("5", 5, "First.", "text one", "https://indiacode.gov.in/handle/1/1"),
        IndiaCodeSection("5", 9, "Second.", "text two", "https://indiacode.gov.in/handle/1/2"),
    ]
    write_section_documents(_entry(), sections, tmp_path)
    folder = tmp_path / "indiacode" / "code-wages-2019"
    ids = [
        LegalDocument.model_validate_json(p.read_text(encoding="utf-8")).doc_id
        for p in sorted(folder.glob("*.json"))
    ]
    assert ids == ["code-wages-2019-s5", "code-wages-2019-s5-o9"]


def test_decimal_order_kept_and_sorted_between_neighbours(tmp_path):
    n, o = _ik("section_number"), _ik("order_number")
    items = [
        _item_with(**{n: "16", o: "16"}),
        _item_with(**{n: "15A", o: "15.1"}),
        _item_with(**{n: "15", o: "15"}),
    ]
    sections = _fetch(items)
    assert [s.section_number for s in sections] == ["15", "15A", "16"]
    write_section_documents(_entry(), sections, tmp_path)
    names = sorted(p.name for p in (tmp_path / "indiacode" / "code-wages-2019").iterdir())
    assert names == ["s0015.1.json", "s0015.json", "s0016.json"]


def test_duplicate_with_decimal_order_suffix(tmp_path):
    sections = [
        IndiaCodeSection("5", 5, "A.", "one", "https://indiacode.gov.in/handle/1/1"),
        IndiaCodeSection("5", "15.1", "B.", "two", "https://indiacode.gov.in/handle/1/2"),
    ]
    write_section_documents(_entry(), sections, tmp_path)
    ids = {
        LegalDocument.model_validate_json(p.read_text(encoding="utf-8")).doc_id
        for p in (tmp_path / "indiacode" / "code-wages-2019").glob("s*.json")
    }
    assert ids == {"code-wages-2019-s5", "code-wages-2019-s5-o15.1"}


def test_write_clears_stale_section_files(tmp_path):
    folder = tmp_path / "indiacode" / "code-wages-2019"
    folder.mkdir(parents=True)
    (folder / "s0099.json").write_text("{}", encoding="utf-8")
    section = IndiaCodeSection("1", 1, "H.", "text", "https://indiacode.gov.in/handle/1/1")
    write_section_documents(_entry(), [section], tmp_path)
    assert [p.name for p in folder.iterdir()] == ["s0001.json"]


def test_failed_cache_write_keeps_old_file_and_leaves_no_temp(tmp_path, monkeypatch):
    from src.legal import india_code

    cache = tmp_path / "page-0.json"
    cache.write_text('{"old": true}', encoding="utf-8")

    def boom(*a, **k):
        raise OSError("disk gone")

    monkeypatch.setattr(india_code.os, "replace", boom)
    with pytest.raises(OSError):
        india_code._write_cache(cache, {"new": True})
    assert json.loads(cache.read_text(encoding="utf-8")) == {"old": True}
    assert [p.name for p in tmp_path.iterdir()] == ["page-0.json"]
