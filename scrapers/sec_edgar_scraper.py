#!/usr/bin/env python3
"""SEC EDGAR scraper for ReguLens.

Reads a company's filing index from data.sec.gov (submissions JSON), downloads
the primary document of each matching filing from www.sec.gov/Archives,
strips HTML/XML markup and writes one JSON file per filing to data/sec/.

SEC fair-access rules: at most 10 requests/second across all sec.gov hosts, and
a User-Agent that identifies you ("ProjectName ContactEmail"). Requests without
one get 403 Forbidden.

Usage:
    export SEC_CONTACT_EMAIL=you@example.com
    python scrapers/sec_edgar_scraper.py --tickers AAPL JPM --forms 10-K --limit 2
    python scrapers/sec_edgar_scraper.py --ciks 320193 --forms 10-K 10-Q 8-K --limit 5
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import threading
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import requests
from bs4 import BeautifulSoup, Comment, XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

log = logging.getLogger("sec_edgar")

PROJECT_NAME = "ReguLens"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession_nodash}/{document}"
TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"

MAX_REQUESTS_PER_SECOND = 10
MAX_RETRIES = 5
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class RateLimiter:
    """Thread-safe limiter that spaces calls at least 1/rate seconds apart.

    Even spacing is stricter than a per-second bucket: there are never more
    than `rate` requests in any one-second window, bursts included.
    """

    def __init__(self, rate: float):
        # 2% margin: with exact 1/rate spacing, timer jitter can squeeze an
        # 11th call into a 1-second window.
        self.interval = 1.02 / rate
        self._lock = threading.Lock()
        self._next_allowed = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            if now < self._next_allowed:
                time.sleep(self._next_allowed - now)
                now = self._next_allowed
            self._next_allowed = now + self.interval


class SecClient:
    def __init__(self, user_agent: str, rate: float = MAX_REQUESTS_PER_SECOND):
        if rate > MAX_REQUESTS_PER_SECOND:
            raise ValueError(f"SEC allows at most {MAX_REQUESTS_PER_SECOND} requests/second")
        self.limiter = RateLimiter(rate)
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": user_agent,
                "Accept-Encoding": "gzip, deflate",
            }
        )

    def get(self, url: str) -> requests.Response:
        """GET with rate limiting and backoff on 429/5xx. Every attempt, retries
        included, goes through the limiter."""
        for attempt in range(1, MAX_RETRIES + 1):
            self.limiter.wait()
            try:
                resp = self.session.get(url, timeout=(10, 60))
            except (requests.ConnectionError, requests.Timeout) as exc:
                if attempt == MAX_RETRIES:
                    raise
                log.warning("Network error on %s (%s); retrying", url, exc)
                time.sleep(2**attempt)
                continue

            if resp.status_code == 403:
                raise PermissionError(
                    f"403 Forbidden from {url}. SEC rejected the request; check that the "
                    f"User-Agent ({self.session.headers['User-Agent']!r}) has a real contact email."
                )
            if resp.status_code == 429 or resp.status_code >= 500:
                if attempt == MAX_RETRIES:
                    resp.raise_for_status()
                delay = float(resp.headers.get("Retry-After", 2**attempt))
                log.warning("HTTP %s on %s; backing off %.0fs", resp.status_code, url, delay)
                time.sleep(delay)
                continue

            resp.raise_for_status()
            return resp
        raise RuntimeError("unreachable")

    def get_json(self, url: str) -> dict:
        return self.get(url).json()


# --------------------------------------------------------------------------- #
# Text extraction
# --------------------------------------------------------------------------- #

BLOCK_TAGS = {
    "p", "div", "br", "tr", "li", "table", "section", "article",
    "h1", "h2", "h3", "h4", "h5", "h6", "pre", "blockquote", "hr",
}
CELL_TAGS = {"td", "th"}
DROP_TAGS = ["script", "style", "head", "noscript", "ix:header", "xbrli:context"]
HIDDEN_STYLE_RE = re.compile(r"display\s*:\s*none", re.I)


def html_to_text(markup: str) -> str:
    """Strip HTML/XML tags, keeping paragraph and table-row breaks.

    Handles inline XBRL filings: the hidden <ix:header> block (thousands of
    machine-readable facts) is dropped so only the human-readable text remains.
    """
    soup = BeautifulSoup(markup, "lxml")

    for tag in soup.find_all(DROP_TAGS):
        tag.decompose()
    for tag in soup.find_all(style=HIDDEN_STYLE_RE):
        tag.decompose()
    for comment in soup.find_all(string=lambda s: isinstance(s, Comment)):
        comment.extract()

    # Mark structure with whitespace so get_text() doesn't glue blocks together.
    for tag in soup.find_all(CELL_TAGS):
        tag.append(" \t ")
    for tag in soup.find_all(BLOCK_TAGS):
        tag.append("\n")

    text = soup.get_text()
    text = text.replace("\xa0", " ").replace("​", "")
    lines = (re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines())
    text = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def raw_text_to_text(raw: str) -> str:
    """Pre-2001 filings are plain .txt SGML; strip any embedded tags."""
    if "<" in raw and ">" in raw:
        return html_to_text(raw)
    return re.sub(r"\n{3,}", "\n\n", raw).strip()


# --------------------------------------------------------------------------- #
# EDGAR lookups
# --------------------------------------------------------------------------- #


def resolve_tickers(client: SecClient, tickers: list[str]) -> list[int]:
    mapping = client.get_json(TICKERS_URL)
    by_ticker = {row["ticker"].upper(): int(row["cik_str"]) for row in mapping.values()}
    ciks = []
    for ticker in tickers:
        cik = by_ticker.get(ticker.upper())
        if cik is None:
            log.error("Unknown ticker: %s", ticker)
        else:
            ciks.append(cik)
    return ciks


def recent_filings(submissions: dict, forms: set[str] | None, limit: int | None) -> list[dict]:
    """Flatten the column-oriented `filings.recent` block into one dict per filing.

    `recent` holds the latest ~1000 filings (or one year, whichever is more),
    which covers typical compliance use; older filings live in `filings.files`.
    """
    recent = submissions["filings"]["recent"]
    keys = list(recent.keys())
    rows = [dict(zip(keys, values)) for values in zip(*(recent[k] for k in keys))]
    rows = [r for r in rows if r.get("primaryDocument") and (not forms or r["form"] in forms)]
    if not limit:
        return rows
    # Apply the limit per form type so frequent 8-Ks don't crowd out the 10-K.
    kept, per_form = [], {}
    for r in rows:  # newest first
        if per_form.get(r["form"], 0) < limit:
            per_form[r["form"]] = per_form.get(r["form"], 0) + 1
            kept.append(r)
    return kept


def scrape_filing(client: SecClient, cik: int, company: str, filing: dict, out_dir: Path,
                  overwrite: bool) -> Path | None:
    accession = filing["accessionNumber"]
    form = filing["form"]
    filing_date = filing["filingDate"]
    safe_form = re.sub(r"[^A-Za-z0-9-]+", "_", form)
    out_path = out_dir / f"{cik:010d}" / f"{safe_form}_{filing_date}_{accession}.json"
    if out_path.exists() and not overwrite:
        log.info("Skipping %s (already saved)", out_path.name)
        return None

    url = ARCHIVE_URL.format(
        cik=cik, accession_nodash=accession.replace("-", ""), document=filing["primaryDocument"]
    )
    resp = client.get(url)
    resp.encoding = resp.encoding or "utf-8"
    body = resp.text
    doc = filing["primaryDocument"].lower()
    text = raw_text_to_text(body) if doc.endswith(".txt") else html_to_text(body)

    period = filing.get("reportDate") or filing_date
    record = {
        "source": "SEC EDGAR",
        "source_url": url,
        "title": f"{company} {form} for period {period}",
        "date": filing_date,
        "retrieved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "metadata": {
            "company": company,
            "cik": f"{cik:010d}",
            "form": form,
            "accession_number": accession,
            "filing_date": filing_date,
            "report_date": filing.get("reportDate") or None,
            "primary_document": filing["primaryDocument"],
            "description": filing.get("primaryDocDescription") or None,
            "char_count": len(text),
        },
        "text": text,
    }
    write_json(out_path, record)
    log.info("Saved %s (%s chars)", out_path.relative_to(out_dir.parent), f"{len(text):,}")
    return out_path


def write_json(path: Path, obj: dict) -> None:
    """Write via a temp file so an interrupted run never leaves half a JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def build_user_agent(contact_email: str | None) -> str:
    if not contact_email or not EMAIL_RE.match(contact_email):
        sys.exit(
            "SEC requires a contact email in the User-Agent. Pass --contact-email "
            "or set SEC_CONTACT_EMAIL (e.g. export SEC_CONTACT_EMAIL=you@example.com)."
        )
    return f"{PROJECT_NAME} {contact_email}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    target = parser.add_argument_group("companies (at least one)")
    target.add_argument("--ciks", nargs="+", type=int, default=[], help="SEC Central Index Keys")
    target.add_argument("--tickers", nargs="+", default=[], help="ticker symbols, resolved to CIKs")
    parser.add_argument("--forms", nargs="+", default=["10-K"],
                        help="form types to keep (default: 10-K). Use 'ALL' for every form")
    parser.add_argument("--limit", type=int, default=5, help="max filings per form type per company, newest first (0 = no limit)")
    parser.add_argument("--contact-email", default=os.environ.get("SEC_CONTACT_EMAIL"),
                        help="contact email for the User-Agent (default: $SEC_CONTACT_EMAIL)")
    parser.add_argument("--rate", type=float, default=MAX_REQUESTS_PER_SECOND,
                        help=f"requests per second, max {MAX_REQUESTS_PER_SECOND}")
    parser.add_argument("--out-dir", type=Path, default=DATA_DIR / "sec")
    parser.add_argument("--overwrite", action="store_true", help="re-download filings already saved")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    if not args.ciks and not args.tickers:
        parser.error("give at least one of --ciks or --tickers")

    client = SecClient(build_user_agent(args.contact_email), rate=args.rate)
    forms = None if [f.upper() for f in args.forms] == ["ALL"] else set(args.forms)

    ciks = list(dict.fromkeys(args.ciks + resolve_tickers(client, args.tickers)))
    saved = failed = 0
    for cik in ciks:
        try:
            submissions = client.get_json(SUBMISSIONS_URL.format(cik=cik))
        except requests.HTTPError as exc:
            log.error("Could not load submissions for CIK %s: %s", cik, exc)
            failed += 1
            continue
        company = submissions.get("name", f"CIK {cik}")
        filings = recent_filings(submissions, forms, args.limit or None)
        log.info("%s (CIK %s): %d matching filings", company, cik, len(filings))

        for filing in filings:
            try:
                if scrape_filing(client, cik, company, filing, args.out_dir, args.overwrite):
                    saved += 1
            except PermissionError:
                raise
            except Exception as exc:  # one bad filing shouldn't stop the batch
                log.error("Failed %s %s: %s", filing["form"], filing["accessionNumber"], exc)
                failed += 1

    log.info("Done: %d saved, %d failed", saved, failed)
    return 1 if failed and not saved else 0


if __name__ == "__main__":
    sys.exit(main())
