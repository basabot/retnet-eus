#!/usr/bin/env python3
"""Clean scraper for BDB (bdb.bertsozale.eus) using the XML sitemap.

Extracts bertso text exclusively from ``<div id="transkripzioa">`` (nodes
after ``<hr/>``), along with the author (``<h4>``) and meter (``Neurria:``).
Rejects pages without transcription or containing only metadata.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from bs4 import BeautifulSoup, NavigableString, Tag

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.bertso_eval import evaluate_stanza, split_stanzas, syllable_range  # noqa: E402

SITEMAP_URL = "https://bdb.bertsozale.eus/web/sitemap/view/bertso"
OUT_FILE = "data/bertsos_raw.jsonl"
DONE_FILE = "data/bertsos_bdb_done.txt"
_META_MARKERS = ("Neurria:", "Kokapena:", "XDZ - Xenpelar")
_NON_SPEAKER_META = frozenset({
    "puntua", "doinua", "neurria", "iturria", "gaia", "oharra", "bertsoa",
})
_BIS_RE = re.compile(r"\s*\(bis\)\s*$", re.IGNORECASE)
_CAP_WORD = r"[A-ZÁÉÍÓÚÑ][a-zA-ZáéíóúñÁÉÍÓÚÑ'\-]{1,22}"
# Standalone speaker with colon: "Gaztelurrutia:", "I. Zelaia:", "Sustrai Colina:"
_SPEAKER_COLON_RE = re.compile(
    rf"^((?:[A-ZÁÉÍÓÚÑ]\.\s*)?{_CAP_WORD}(?:\s+{_CAP_WORD})?)\s*:$"
)
# Standalone initial + surname without colon: "A. Arzallus"
_SPEAKER_INIT_RE = re.compile(rf"^([A-ZÁÉÍÓÚÑ]\.\s+{_CAP_WORD})$")
# Standalone single capitalized word: "Lizaso"
_SPEAKER_SINGLE_RE = re.compile(r"^([A-ZÁÉÍÓÚÑ][a-zA-ZáéíóúñÁÉÍÓÚÑ'\-]{2,20})$")
# Inline speaker prefix: "S. Jauregi: Ederrik baldin bada" or "Egaña: Urgul..."
_SPEAKER_INLINE_INIT_RE = re.compile(rf"^([A-ZÁÉÍÓÚÑ]\.\s+{_CAP_WORD}):\s+(.+)$")
_SPEAKER_INLINE_WORD_RE = re.compile(rf"^({_CAP_WORD}):\s+(.+)$")


def _author_tokens(author_field: str) -> set[str]:
    return {t.lower() for t in re.findall(r"[A-Za-zÁÉÍÓÚÑáéíóúñ'\-]{3,}", author_field or "")}


def _next_non_empty(lines: list[str], start: int) -> str:
    for j in range(start, len(lines)):
        if lines[j]:
            return lines[j]
    return ""


def _annotate_speaker_turns(lines: list[str], author_field: str) -> list[str]:
    """Detect bertsolari turn markers in BDB transcriptions and normalize to [TXANDA: X].

    Handles real BDB conventions observed in the wild:
      - Standalone name with colon: ``Gaztelurrutia:``, ``I. Zelaia:``, ``J. Uria:``
      - Standalone initial + surname: ``A. Arzallus``
      - Standalone single name in multi-author sessions: ``Lizaso``
      - Inline speaker prefix on verse 1: ``S. Jauregi: Ederrik...`` / ``Egaña: Urgul...``

    Always places a blank line BEFORE ``[TXANDA: X]`` and skips any blank lines
    immediately AFTER ``[TXANDA: X]`` so ``split_stanzas`` keeps the tag attached
    as line 0 of the following stanza (consumed by ``pack_bertsos.py``).
    """
    author_toks = _author_tokens(author_field)
    multi_author = "," in (author_field or "")
    # Pre-scan: if any line clearly uses "Name:" speaker prefix, single-word
    # "Name: verse" lines in the same record are also treated as speaker turns.
    has_speaker_colons = any(
        _SPEAKER_COLON_RE.match(ln) or _SPEAKER_INLINE_INIT_RE.match(ln)
        for ln in lines if ln
    )

    out: list[str] = []
    skip_blank = False

    def _emit_txanda(name: str) -> None:
        nonlocal skip_blank
        if out and out[-1] != "":
            out.append("")
        out.append(f"[TXANDA: {name.strip()}]")
        skip_blank = True

    for i, ln in enumerate(lines):
        if not ln:
            if skip_blank:
                continue
            if out and out[-1] != "":
                out.append("")
            continue

        m_col = _SPEAKER_COLON_RE.match(ln)
        if m_col:
            _emit_txanda(m_col.group(1))
            continue

        m_init = _SPEAKER_INIT_RE.match(ln)
        if m_init and len(_next_non_empty(lines, i + 1).split()) >= 2:
            _emit_txanda(m_init.group(1))
            continue

        m_in_init = _SPEAKER_INLINE_INIT_RE.match(ln)
        if m_in_init:
            _emit_txanda(m_in_init.group(1))
            out.append(m_in_init.group(2).strip())
            skip_blank = False
            continue

        m_in_word = _SPEAKER_INLINE_WORD_RE.match(ln)
        if m_in_word:
            cand = m_in_word.group(1)
            if cand.lower() in author_toks or has_speaker_colons:
                _emit_txanda(cand)
                out.append(m_in_word.group(2).strip())
                skip_blank = False
                continue

        m_single = _SPEAKER_SINGLE_RE.match(ln)
        if m_single:
            word = m_single.group(1)
            w_low = word.lower()
            is_author = w_low in author_toks
            # Avoid tagging single-word agglutinative verse lines (>=5 syllables,
            # e.g. "Kaixomaitiarako") or BDB section labels as speaker turns.
            is_plausible_nick = (
                multi_author
                and w_low not in _NON_SPEAKER_META
                and syllable_range(word)[1] <= 4
            )
            if (is_author or is_plausible_nick) and len(_next_non_empty(lines, i + 1).split()) >= 2:
                _emit_txanda(word)
                continue

        skip_blank = False
        out.append(ln)
    return out


def get_sitemap_urls(sitemap_url: str = SITEMAP_URL) -> list[str]:
    req = urllib.request.Request(sitemap_url, headers={"User-Agent": "RetNet-Eus/1.0"})
    try:
        xml_data = urllib.request.urlopen(req, timeout=20).read()
    except Exception as e:
        print(f"Error fetching sitemap: {e}")
        return []
    root = ET.fromstring(xml_data)
    ns = {"ns": "http://www.sitemaps.org/schemas/sitemap/0.9"}
    return [loc.text for loc in root.findall(".//ns:loc", ns) if loc.text]


def _extract_dl_metadata(soup: BeautifulSoup) -> dict[str, str]:
    """Extracts <dt>/<dd> pairs from BDB record panels (gaia, doinua, lana, etc.)."""
    meta: dict[str, str] = {}
    for dl in soup.find_all("dl", class_="dl-horizontal"):
        for dt in dl.find_all("dt"):
            dd = dt.find_next_sibling("dd")
            if not dd:
                continue
            key = re.sub(r"\s+", " ", dt.get_text(" ", strip=True)).lower()
            val = re.sub(r"\s+", " ", dd.get_text(" ", strip=True)).strip()
            if not val:
                continue
            if "jarritako gaia" in key:
                meta["gaia"] = val
            elif key == "doinua":
                meta["doinua"] = val
            elif key == "lana":
                meta["lana"] = val
            elif key == "kategoria":
                meta["kategoria"] = val
            elif "neurria" in key:
                meta["neurria"] = val
    return meta


def parse_bdb_html(html: str, url: str) -> dict | None:
    """Parses the HTML of a BDB bertso record. Returns None if no verse is present."""
    if not html or "ez du transkripziorik" in html.lower():
        return None
    soup = BeautifulSoup(html, "html.parser")
    div = soup.find("div", id="transkripzioa")
    if not div:
        return None

    dl_meta = _extract_dl_metadata(soup)

    # Author in <h4>: "... [Bertsoa] / Gregorio Larrañaga \"Mañukorta\""
    author = "Ezezaguna"
    h4 = div.find("h4")
    if h4:
        h4_txt = re.sub(r"\s+", " ", h4.get_text(" ", strip=True))
        if "/" in h4_txt:
            author = h4_txt.split("/", 1)[1].strip() or "Ezezaguna"

    # Meter (Neurria): prefer <dl> metadata panel, fallback to <span class="emaitza_sekzioa">
    neurria = dl_meta.get("neurria", "Ezezaguna")
    if neurria == "Ezezaguna":
        for span in div.find_all("span", class_="emaitza_sekzioa"):
            if "neurria" in span.get_text(strip=True).lower():
                sib = span.next_sibling
                if sib:
                    val = re.sub(r"\s+", " ", str(sib)).strip(" \xa0\r\n\t")
                    if val:
                        neurria = val
                break

    # Verse text: strictly the nodes AFTER <hr/>
    hr = div.find("hr")
    if not hr:
        return None

    parts: list[str] = []
    for node in hr.next_siblings:
        if isinstance(node, NavigableString):
            # Ignore HTML formatting newlines; actual line breaks are <br/>
            txt = re.sub(r"[\r\n\t\xa0]+", " ", str(node))
            parts.append(txt)
        elif isinstance(node, Tag):
            if node.name == "br":
                parts.append("\n")
            else:
                parts.append(node.get_text(separator="\n"))

    raw_text = "".join(parts).replace("\r\n", "\n").replace("\r", "\n")
    # Normalize lines while preserving blank lines between stanzas
    lines_out: list[str] = []
    blank_run = 0
    for ln in raw_text.split("\n"):
        cleaned = _BIS_RE.sub("", re.sub(r"[ \t\xa0]+", " ", ln).strip()).strip()
        if not cleaned:
            blank_run += 1
            if blank_run == 1 and lines_out:
                lines_out.append("")
        else:
            blank_run = 0
            lines_out.append(cleaned)
    while lines_out and lines_out[-1] == "":
        lines_out.pop()
    lines_out = _annotate_speaker_turns(lines_out, author)
    testua = "\n".join(lines_out).strip()

    # Fail-safe guard against metadata-only pages or texts without real verses
    if not testua or any(m in testua for m in _META_MARKERS):
        return None
    non_empty = [ln for ln in lines_out if ln]
    if len(non_empty) < 4:
        return None

    rec = {
        "id": url,
        "egilea": author,
        "neurria": neurria,
        "testua": testua,
    }
    for k in ("gaia", "doinua", "lana", "kategoria"):
        if k in dl_meta:
            rec[k] = dl_meta[k]
    return rec


def extract_bdb_bertso(url: str) -> dict | None:
    req = urllib.request.Request(url, headers={"User-Agent": "RetNet-Eus/1.0"})
    try:
        html = urllib.request.urlopen(req, timeout=15).read().decode("utf-8", errors="ignore")
    except Exception:
        return None
    return parse_bdb_html(html, url)


def classify_bdb_quality(data: dict) -> dict:
    stanzas = split_stanzas(data["testua"])
    has_potto = any(evaluate_stanza(st)["has_potto"] for st in stanzas if len(st) >= 4)
    if has_potto:
        data["quality_tier"] = "3"
        data["artistic_value"] = "flawed"
    else:
        data["quality_tier"] = "2"
        data["artistic_value"] = "standard"
    return data


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=OUT_FILE)
    ap.add_argument("--done-file", default=DONE_FILE,
                    help="persistent log of ALL visited URLs (avoids re-fetching empty pages)")
    ap.add_argument("--max-pages", type=int, default=0,
                    help="0 = unlimited; >0 caps new URLs to process")
    ap.add_argument("--delay", type=float, default=1.0)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(args.done_file) or ".", exist_ok=True)
    urls = get_sitemap_urls(SITEMAP_URL)
    print(f"Found {len(urls)} urls in sitemap.")

    visited_urls: set[str] = set()
    if os.path.exists(args.out):
        with open(args.out, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        bid = json.loads(line).get("id")
                        if bid:
                            visited_urls.add(bid)
                    except json.JSONDecodeError:
                        pass
    if os.path.exists(args.done_file):
        with open(args.done_file, "r", encoding="utf-8") as f:
            for line in f:
                u = line.strip()
                if u:
                    visited_urls.add(u)
    print(f"Resuming... {len(visited_urls)} URLs already visited/saved.")

    processed = 0
    saved = 0
    with (open(args.out, "a", encoding="utf-8") as f_out,
          open(args.done_file, "a", encoding="utf-8") as f_done):
        for url in urls:
            if url in visited_urls:
                continue
            if args.max_pages > 0 and processed >= args.max_pages:
                break
            processed += 1
            data = extract_bdb_bertso(url)
            if data:
                classify_bdb_quality(data)
                f_out.write(json.dumps(data, ensure_ascii=False) + "\n")
                f_out.flush()
                saved += 1
            f_done.write(url + "\n")
            f_done.flush()
            visited_urls.add(url)
            if processed % 100 == 0:
                print(f"[BDB] processed={processed} saved={saved} total_visited={len(visited_urls)}/{len(urls)}", flush=True)
            time.sleep(args.delay)

    print(f"Done. Processed {processed}, saved {saved} clean bertsos to {args.out}.")


if __name__ == "__main__":
    main()
