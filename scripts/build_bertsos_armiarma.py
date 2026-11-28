#!/usr/bin/env python3
"""Clean scraper for Armiarma classics (Tier 1: Xenpelar, Bilintx, Etxahun, etc.).

Extracts the title from ``<font class="titulua">`` and the poem strictly from
its enclosing ``<td>``, preserving blank lines between stanzas and stripping
navigation links (``aurrekoa``/``hurrengoa``) and standalone years.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.error
import urllib.request
from bs4 import BeautifulSoup

OUT_FILE = "data/bertsos_raw.jsonl"
_NAV_WORDS = {"aurrekoa", "hurrengoa"}
_YEAR_RE = re.compile(r"^\d{4}$")

CLASSIC_AUTHORS = {
    "Xenpelar": "https://klasikoak.armiarma.eus/idazlanak/X/Xenpelar.htm",
    "Bilintx": "https://klasikoak.armiarma.eus/idazlanak/B/Bilintx.htm",
    "Etxahun": "https://klasikoak.armiarma.eus/idazlanak/E/Etxahun.htm",
    "Iparragirre": "https://klasikoak.armiarma.eus/idazlanak/I/IparragirreEresiak.htm",
    "Txirrita": "https://klasikoak.armiarma.eus/idazlanak/T/Txirrita.htm",
}


def extract_bertso_links(index_url: str) -> list[str]:
    req = urllib.request.Request(index_url, headers={"User-Agent": "RetNet-Eus/1.0"})
    try:
        html = urllib.request.urlopen(req, timeout=15).read().decode("iso-8859-1", errors="ignore")
    except Exception as e:
        print(f"Error loading {index_url}: {e}")
        return []
    soup = BeautifulSoup(html, "html.parser")
    base_url = index_url.rsplit("/", 1)[0]
    links: list[str] = []
    for a in soup.find_all("a", class_="linkgorri1"):
        href = a.get("href")
        if href and href.endswith(".htm"):
            links.append(f"{base_url}/{href}")
    return links


def parse_armiarma_html(html: str, url: str, author: str) -> dict | None:
    """Extracts clean title + verses without HTML navigation from an Armiarma page."""
    if not html:
        return None
    soup = BeautifulSoup(html, "html.parser")
    tit_font = soup.find("font", class_="titulua")
    izenburua = ""
    poem_td = None
    if tit_font is not None:
        izenburua = re.sub(r"\s+", " ", tit_font.get_text(" ", strip=True))
        poem_td = tit_font.find_parent("td")

    lines_out: list[str] = []
    if poem_td is not None:
        # On Armiarma each verse is in <font size="2">; an empty <font size="2">
        # marks a stanza break.
        blank_run = 0
        for font in poem_td.find_all("font"):
            if "titulua" in (font.get("class") or []):
                continue
            txt = re.sub(r"[ \t\xa0]+", " ", font.get_text(" ", strip=True)).strip()
            if not txt:
                blank_run += 1
                if blank_run == 1 and lines_out:
                    lines_out.append("")
                continue
            if txt.lower() in _NAV_WORDS or _YEAR_RE.match(txt):
                continue
            blank_run = 0
            lines_out.append(txt)
    else:
        # Conservative fallback if a classic page does not use class="titulua"
        for td in soup.find_all("td"):
            if not td.has_attr("width") and td.find("br") and not td.find("table"):
                raw_lines = [re.sub(r"[ \t\xa0]+", " ", ln).strip()
                             for ln in td.get_text(separator="\n").split("\n")]
                filtered = [ln for ln in raw_lines
                            if ln and ln.lower() not in _NAV_WORDS and not _YEAR_RE.match(ln)]
                if len(filtered) > 5:
                    lines_out = filtered
                    break

    while lines_out and lines_out[-1] == "":
        lines_out.pop()
    non_empty = [ln for ln in lines_out if ln]
    if len(non_empty) < 4:
        return None

    return {
        "id": url,
        "egilea": author,
        "izenburua": izenburua,
        "testua": "\n".join(lines_out),
        "quality_tier": "1",
        "artistic_value": "masterpiece",
    }


def parse_bertso_page(url: str, author: str) -> dict | None:
    req = urllib.request.Request(url, headers={"User-Agent": "RetNet-Eus/1.0"})
    try:
        html = urllib.request.urlopen(req, timeout=15).read().decode("iso-8859-1", errors="ignore")
    except Exception:
        return None
    return parse_armiarma_html(html, url, author)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=OUT_FILE)
    ap.add_argument("--delay", type=float, default=1.0)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    existing: set[str] = set()
    if os.path.exists(args.out):
        with open(args.out, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        existing.add(json.loads(line).get("id"))
                    except json.JSONDecodeError:
                        pass

    saved = 0
    with open(args.out, "a", encoding="utf-8") as f:
        for author, index_url in CLASSIC_AUTHORS.items():
            links = extract_bertso_links(index_url)
            print(f"{author}: {len(links)} links")
            for url in links:
                if url in existing:
                    continue
                data = parse_bertso_page(url, author)
                if data:
                    f.write(json.dumps(data, ensure_ascii=False) + "\n")
                    f.flush()
                    existing.add(url)
                    saved += 1
                time.sleep(args.delay)
    print(f"Done. Saved {saved} new Armiarma bertsos to {args.out}.")


if __name__ == "__main__":
    main()
