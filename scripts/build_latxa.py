#!/usr/bin/env python3
"""Streaming open-license Basque corpus builder from HiTZ/latxa-corpus-v2.

Streams ``.jsonl.gz`` shards directly from Hugging Face over HTTPS into the
exact binary split format consumed by ``src/train.py`` and
``src/evalstrat.py`` (``corpus_train.bin``, ``corpus_dev.bin``,
``manifest_train.jsonl``, ``manifest_dev.jsonl``, and ``split_stats.json``),
without materializing intermediate JSONL or Arrow caches on disk.

Design guarantees:
  - **Strict open-license filtering (default ``open-commercial``):** accepts
    only documents with explicit derivative-safe & commercial-safe open
    licenses (CC0, Public Domain, CC-BY, CC-BY-SA — strictly rejecting
    ``NC``, ``ND``, and missing licenses), plus official Basque Parliament
    public proceedings (``parleus``, exempt public-body records under Spanish
    LPI Art. 13 / Ley 37/2007) unless ``--exclude-parleus`` is passed.
    Web-crawl configs without per-document open licenses (CulturaX, FineWeb2,
    FinePDFs, HPLT, Colossal OSCAR) are excluded by default.
  - **Poetry-blind base model:** filters out bertsolarismo/poetry domains
    (``bdb.bertsozale.eus``, ``armiarma.eus``, ``basquepoetry``, etc.) and
    Phase 3 prompt markers so the base model remains blind to Basque verse.
  - **Zero exact train/dev leakage:** processes ``validation`` shards BEFORE
    ``train`` shards using a compact 16-byte SHA-256 prefix hash set; any
    document matching a dev hash or earlier train hash is dropped.
  - **Shard-level idempotent resume:** tracks completed shards in
    ``done_shards.jsonl`` and buffers each shard atomically before committing
    its bytes and manifest entries.

Usage:
    # Fast smoke test (first 200 records per validation/train shard into tmp)
    .venv/bin/python scripts/build_latxa.py --smoke 200

    # Full open-license build (~4.5 GB net, ~15-30 min depending on bandwidth)
    .venv/bin/python scripts/build_latxa.py --out-dir data/corpus/latxa_open
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import logging
import os
import re
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Callable, Iterable, Iterator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.charset import to_uint8  # noqa: E402
from src.validate import count_words  # noqa: E402

log = logging.getLogger("build_latxa")

HF_REPO = "HiTZ/latxa-corpus-v2"
HF_TREE_API = f"https://huggingface.co/api/datasets/{HF_REPO}/tree/main"
HF_RESOLVE_BASE = f"https://huggingface.co/datasets/{HF_REPO}/resolve/main"
USER_AGENT = "RetNet-Eus/1.0 (+https://github.com/basabot/retnet-eus)"

# Config name -> (HF folder, stratum, default_public_license_or_None)
# If default_public_license is None, per-document meta.license MUST pass
# is_open_license(). Only legally public official texts carry a non-None
# default (Spanish LPI Art. 13 / Ley 37/2007 public-sector open reuse).
CONFIG_SPECS: dict[str, tuple[str, str, str | None]] = {
    "wikipedia": ("wikipedia", "wiki", None),
    "zelaihandi": ("zelaihandi", "prensa", None),
    "euscrawl-v2": ("euscrawl-v2-free", "crawl", None),
    "aldizkariak": ("aldizkariak", "prensa", None),
    "parleus": ("parleus", "parlamento", "public-domain (parleus)"),
    # Official gazettes — excluded from default configs due to legal boilerplate
    "bopv": ("bopv", "boletines", "public-domain (bopv)"),
    "bog": ("bog", "boletines", "public-domain (bog)"),
    "botha": ("botha", "boletines", "public-domain (botha)"),
}

DEFAULT_OPEN_CONFIGS: tuple[str, ...] = (
    "wikipedia",
    "zelaihandi",
    "euscrawl-v2",
    "aldizkariak",
    "parleus",
)

# Domains/substrings blocked to keep the base prose model strictly poetry-blind
BLOCKED_DOMAINS: tuple[str, ...] = (
    "bdb.bertsozale.eus",
    "bertsozale.eus",
    "armiarma.eus",
    "basquepoetry",
    "bertsolari.eus",
    "bertsoa.eus",
)

_PHASE3_MARKERS: tuple[str, ...] = ("[BERTSOA]", "[NEURRIA:", "[OINAK:")

# License token patterns (case-insensitive after whitespace/punctuation norm)
_NC_TOKEN_RE = re.compile(r"(?:^|[^a-z])nc(?:$|[^a-z])|non[- ]?commercial")
_ND_TOKEN_RE = re.compile(r"(?:^|[^a-z])nd(?:$|[^a-z])|no[- ]?deriv")
_OPEN_PREFIX_RE = re.compile(
    r"^(?:"
    r"cc0(?:\b|[\s\-/])|"
    r"cc[\s\-]+by(?:[\s\-]+sa)?(?:\b|[\s\-/0-9.])|"
    r"cc[\s\-]+by[\s\-]+nc(?:[\s\-]+sa)?(?:\b|[\s\-/0-9.])|"
    r"public[\s\-]+domain(?:\b|[\s\-/()])|"
    r"pd(?:\b|$)|"
    r"mit(?:\b|$)|"
    r"apache[\s\-]*2(?:\.0)?(?:\b|$)|"
    r"gfdl(?:\b|$)|"
    r"odbl(?:\b|$)"
    r")"
)


def normalize_license(raw: str | None) -> str:
    """Normalize a raw license string for deterministic matching."""
    if not raw or not isinstance(raw, str):
        return ""
    s = re.sub(r"\s+", " ", raw.strip().lower())
    # Common typos/variants
    s = s.replace("creative commons", "cc")
    s = s.replace("cc by-sa", "cc-by-sa").replace("cc by-nc-sa", "cc-by-nc-sa")
    s = s.replace("cc by-nc-nd", "cc-by-nc-nd").replace("cc by-nc", "cc-by-nc")
    s = s.replace("cc by", "cc-by")
    return s


def is_open_license(raw_license: str | None, policy: str = "open-commercial") -> bool:
    """Return True iff ``raw_license`` satisfies the strict open-license policy.

    Policies:
      - ``open-commercial`` (default): CC0, Public Domain, CC-BY, CC-BY-SA,
        MIT, Apache-2.0, GFDL, ODbL. Rejects any ``NC`` or ``ND`` clause and
        rejects empty/unknown licenses.
      - ``open-nc``: additionally permits ``CC-BY-NC`` and ``CC-BY-NC-SA``,
        still rejecting ``ND`` and empty/unknown licenses.
    """
    if policy not in ("open-commercial", "open-nc"):
        raise ValueError(f"unsupported license policy: {policy!r}")
    s = normalize_license(raw_license)
    if not s or s in ("none", "unknown", "other", "all rights reserved"):
        return False
    # Never allow No-Derivatives (cannot train/release derived weights)
    if _ND_TOKEN_RE.search(s):
        return False
    if policy == "open-commercial" and _NC_TOKEN_RE.search(s):
        return False
    return bool(_OPEN_PREFIX_RE.match(s))


def is_poetry_blocked(rec: dict, text: str) -> bool:
    """Return True if record comes from a bertsolarismo/poetry domain or contains markers."""
    meta = rec.get("meta") if isinstance(rec.get("meta"), dict) else {}
    fields = (
        str(rec.get("url") or ""),
        str(meta.get("domain") or ""),
        str(meta.get("source") or ""),
        str(meta.get("url") or ""),
    )
    joined = " ".join(fields).lower()
    if any(dom in joined for dom in BLOCKED_DOMAINS):
        return True
    if any(m in text for m in _PHASE3_MARKERS):
        return True
    return False


def list_hf_shards(folder: str, token: str | None = None) -> list[str]:
    """List ``.jsonl.gz`` shard paths under a folder of HiTZ/latxa-corpus-v2."""
    url = f"{HF_TREE_API}/{folder}"
    headers = {"User-Agent": USER_AGENT}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=30) as resp:
        items = json.loads(resp.read().decode("utf-8"))
    paths = [
        item["path"] for item in items
        if item.get("type") == "file" and str(item.get("path", "")).endswith(".jsonl.gz")
    ]
    paths.sort()
    return paths


def stream_hf_jsonl_gz(path: str, token: str | None = None,
                       max_retries: int = 3) -> Iterator[dict]:
    """Stream JSON records directly from a ``.jsonl.gz`` file on Hugging Face."""
    url = f"{HF_RESOLVE_BASE}/{path}"
    headers = {"User-Agent": USER_AGENT}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as resp:
                with gzip.GzipFile(fileobj=resp) as gz:
                    for raw_line in gz:
                        line = raw_line.strip()
                        if not line:
                            continue
                        try:
                            rec = json.loads(line.decode("utf-8"))
                        except (UnicodeDecodeError, json.JSONDecodeError):
                            continue
                        if isinstance(rec, dict):
                            yield rec
            return
        except (urllib.error.URLError, TimeoutError, EOFError, OSError) as exc:
            last_err = exc
            wait = min(30, 2 ** attempt)
            log.warning("Stream error on %s (attempt %d/%d): %s — retrying in %ds",
                        path, attempt, max_retries, exc, wait)
            time.sleep(wait)
    raise RuntimeError(f"Failed streaming {path} after {max_retries} attempts: {last_err}")


def _shard_side(path: str) -> str | None:
    """Classify a shard filename into ``dev``, ``train``, or ``None`` (test/other)."""
    name = Path(path).name.lower()
    if name.startswith("valid"):
        return "dev"
    if name.startswith("train"):
        return "train"
    return None  # Keep test*.jsonl.gz untouched as held-out evaluation


def _load_existing_state(out_dir: Path) -> tuple[set[str], set[bytes], dict[str, int]]:
    """Load completed shards and existing SHA-256 prefixes for idempotent resume."""
    done_shards: set[str] = set()
    done_path = out_dir / "done_shards.jsonl"
    if done_path.exists():
        with done_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    done_shards.add(json.loads(line)["shard"])
                except (json.JSONDecodeError, KeyError):
                    continue

    seen_hashes: set[bytes] = set()
    offsets = {"train": 0, "dev": 0}
    for side in ("dev", "train"):
        bp = out_dir / f"corpus_{side}.bin"
        mp = out_dir / f"manifest_{side}.jsonl"
        if bp.exists():
            offsets[side] = bp.stat().st_size
        if mp.exists():
            with mp.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                        h = rec.get("sha256", "")
                        if len(h) >= 32:
                            seen_hashes.add(bytes.fromhex(h[:32]))
                    except (json.JSONDecodeError, ValueError):
                        continue
    return done_shards, seen_hashes, offsets


def _recompute_split_stats(out_dir: Path, policy: str, configs: list[str],
                           rejected: Counter, licenses: Counter) -> dict:
    """Recompute exact split_stats.json directly from manifest_{train,dev}.jsonl."""
    counters: dict[str, dict[str, int]] = {}
    train_bytes = 0
    dev_bytes = 0

    for side in ("train", "dev"):
        mp = out_dir / f"manifest_{side}.jsonl"
        if not mp.exists():
            continue
        with mp.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                est = str(rec.get("estrato", "otros"))
                nb = int(rec.get("bytes", 0))
                if nb <= 0:
                    continue
                c = counters.setdefault(est, {
                    "train_docs": 0, "train_bytes": 0,
                    "dev_docs": 0, "dev_bytes": 0, "corpus_bytes": 0,
                })
                c[f"{side}_docs"] += 1
                c[f"{side}_bytes"] += nb
                c["corpus_bytes"] += nb
                if side == "train":
                    train_bytes += nb
                else:
                    dev_bytes += nb

    total_corpus = train_bytes + dev_bytes
    estratos_out: dict[str, dict] = {}
    weights: dict[str, float] = {}
    for est, c in sorted(counters.items()):
        tot_docs = c["train_docs"] + c["dev_docs"]
        estratos_out[est] = {
            **c,
            "dev_frac_realizada": round(c["dev_docs"] / tot_docs, 5) if tot_docs else 0.0,
        }
        weights[est] = c["corpus_bytes"] / total_corpus if total_corpus else 0.0

    stats = {
        "source": HF_REPO,
        "license_policy": policy,
        "configs": configs,
        "estratos": estratos_out,
        "weights": weights,
        "total_corpus_bytes": total_corpus,
        "train_bytes": train_bytes,
        "dev_bytes": dev_bytes,
        "licenses_accepted": dict(licenses.most_common()),
        "rejected": dict(rejected.most_common()),
    }
    with (out_dir / "split_stats.json").open("w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    return stats


def build_latxa_corpus(
    out_dir: str | Path,
    configs: Iterable[str] = DEFAULT_OPEN_CONFIGS,
    license_policy: str = "open-commercial",
    min_words: int = 20,
    max_records_per_shard: int | None = None,
    token: str | None = None,
    shard_lister: Callable[[str], list[str]] | None = None,
    record_streamer: Callable[[str], Iterator[dict]] | None = None,
) -> dict:
    """Stream Latxa Corpus v2 open-licensed shards directly into train/dev ``.bin``.

    ``shard_lister`` and ``record_streamer`` are injectable for offline unit tests.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    cfg_list = list(configs)
    for c in cfg_list:
        if c not in CONFIG_SPECS:
            raise ValueError(f"Unknown Latxa config {c!r}. Valid: {sorted(CONFIG_SPECS)}")

    list_fn = shard_lister or (lambda folder: list_hf_shards(folder, token=token))
    stream_fn = record_streamer or (lambda path: stream_hf_jsonl_gz(path, token=token))

    done_shards, seen_hashes, offsets = _load_existing_state(out_path)
    rejected: Counter = Counter()
    licenses: Counter = Counter()

    # Discover all shards and schedule validation BEFORE train (zero exact leakage!)
    scheduled: list[tuple[str, str, str, str | None, str]] = []
    for cfg in cfg_list:
        folder, stratum, default_lic = CONFIG_SPECS[cfg]
        shards = list_fn(folder)
        for sh in shards:
            side = _shard_side(sh)
            if side is not None:
                scheduled.append((side, cfg, stratum, default_lic, sh))

    # Process all dev shards first, then train shards
    scheduled.sort(key=lambda t: (0 if t[0] == "dev" else 1, t[1], t[4]))
    log.info("Scheduled %d shards (%d dev, %d train) across configs=%s [policy=%s]",
             len(scheduled),
             sum(1 for s in scheduled if s[0] == "dev"),
             sum(1 for s in scheduled if s[0] == "train"),
             cfg_list, license_policy)

    done_file = out_path / "done_shards.jsonl"
    t0 = time.time()

    for idx, (side, cfg, stratum, default_lic, shard_path) in enumerate(scheduled, 1):
        if shard_path in done_shards:
            log.info("[%d/%d] SKIP already done: %s", idx, len(scheduled), shard_path)
            continue

        bin_path = out_path / f"corpus_{side}.bin"
        man_path = out_path / f"manifest_{side}.jsonl"

        # Buffer each shard's manifest + bytes via temp file so a network drop
        # mid-shard never leaves partial unrecorded bytes in corpus_{side}.bin.
        shard_accepted = 0
        shard_bytes = 0
        shard_new_hashes: list[bytes] = []
        cur_off = offsets[side]

        with (tempfile.NamedTemporaryFile("wb", dir=out_path, delete=True) as tmp_bin,
              tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=out_path, delete=True) as tmp_man):
            for rec_i, rec in enumerate(stream_fn(shard_path)):
                if max_records_per_shard is not None and rec_i >= max_records_per_shard:
                    break

                text = rec.get("text")
                if not isinstance(text, str) or not text.strip():
                    rejected["empty"] += 1
                    continue

                if is_poetry_blocked(rec, text):
                    rejected["poetry_domain"] += 1
                    continue

                meta = rec.get("meta") if isinstance(rec.get("meta"), dict) else {}
                raw_lic = meta.get("license")
                if default_lic is not None and not raw_lic:
                    lic_label = default_lic
                else:
                    if not is_open_license(raw_lic, policy=license_policy):
                        norm = normalize_license(raw_lic) or "<missing>"
                        rejected[f"license:{norm}"] += 1
                        continue
                    lic_label = normalize_license(raw_lic)

                payload_body = to_uint8(text)
                if not payload_body:
                    rejected["empty_after_clean"] += 1
                    continue
                n_words = count_words(payload_body.decode("utf-8"))
                if n_words < min_words:
                    rejected["short"] += 1
                    continue

                digest_bytes = hashlib.sha256(payload_body).digest()
                h16 = digest_bytes[:16]
                if h16 in seen_hashes:
                    rejected["dup"] += 1
                    continue

                # Add paragraph separator so adjacent documents never fuse words
                payload = payload_body + b"\n\n"
                nbytes = len(payload)
                tmp_bin.write(payload)
                tmp_man.write(json.dumps({
                    "url": str(rec.get("url") or rec.get("id") or ""),
                    "fuente": f"latxa-{cfg}",
                    "estrato": stratum,
                    "licencia": lic_label,
                    "sha256": digest_bytes.hex(),
                    "palabras": n_words,
                    "bytes": nbytes,
                    "offset": cur_off,
                }, ensure_ascii=False) + "\n")

                seen_hashes.add(h16)
                shard_new_hashes.append(h16)
                cur_off += nbytes
                shard_bytes += nbytes
                shard_accepted += 1
                licenses[lic_label] += 1

            # Atomic commit of the completed shard to corpus_{side}.bin + manifest
            tmp_bin.flush()
            tmp_man.flush()
            if shard_bytes > 0:
                with bin_path.open("ab") as fb, open(tmp_bin.name, "rb") as src_b:
                    while True:
                        chunk = src_b.read(4 * 1024 * 1024)
                        if not chunk:
                            break
                        fb.write(chunk)
                with man_path.open("a", encoding="utf-8") as fm, open(tmp_man.name, "r", encoding="utf-8") as src_m:
                    for line in src_m:
                        fm.write(line)
                offsets[side] = cur_off

        with done_file.open("a", encoding="utf-8") as fd:
            fd.write(json.dumps({
                "shard": shard_path, "side": side,
                "accepted": shard_accepted, "bytes": shard_bytes,
            }) + "\n")
        done_shards.add(shard_path)
        elapsed = time.time() - t0
        log.info("[%d/%d] %s (%s) -> +%d docs (+%.1f MB) | total train=%.2f GB dev=%.1f MB [%.0fs]",
                 idx, len(scheduled), shard_path, side, shard_accepted,
                 shard_bytes / 1e6, offsets["train"] / 1e9, offsets["dev"] / 1e6, elapsed)

    stats = _recompute_split_stats(out_path, license_policy, cfg_list, rejected, licenses)
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default="data/corpus/latxa_open",
                    help="output directory for corpus_{train,dev}.bin & manifests")
    ap.add_argument("--configs", default=",".join(DEFAULT_OPEN_CONFIGS),
                    help=f"comma-separated Latxa v2 configs (default: {','.join(DEFAULT_OPEN_CONFIGS)})")
    ap.add_argument("--exclude-parleus", action="store_true",
                    help="exclude Basque Parliament proceedings (strict CC/PD meta.license only)")
    ap.add_argument("--include-gazettes", action="store_true",
                    help="also include official legal gazettes (bopv, bog, botha)")
    ap.add_argument("--license-policy", choices=("open-commercial", "open-nc"),
                    default="open-commercial",
                    help="open-commercial (default, HF commercial-safe) or open-nc")
    ap.add_argument("--min-words", type=int, default=20,
                    help="minimum words per document after charset cleaning (default: 20)")
    ap.add_argument("--smoke", type=int, default=None, metavar="N",
                    help="process at most N records per shard into a temporary directory")
    ap.add_argument("--token", default=None,
                    help="optional HF token (Latxa v2 is public; token raises rate limits)")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S", stream=sys.stderr)

    configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    if args.exclude_parleus and "parleus" in configs:
        configs.remove("parleus")
    if args.include_gazettes:
        for g in ("bopv", "bog", "botha"):
            if g not in configs:
                configs.append(g)

    out_dir = Path(args.out_dir)
    max_per_shard = None
    if args.smoke is not None:
        out_dir = Path(tempfile.mkdtemp(prefix="latxa_smoke_"))
        max_per_shard = args.smoke
        log.info("SMOKE mode (%d records/shard) -> %s", max_per_shard, out_dir)

    stats = build_latxa_corpus(
        out_dir=out_dir,
        configs=configs,
        license_policy=args.license_policy,
        min_words=args.min_words,
        max_records_per_shard=max_per_shard,
        token=args.token or os.environ.get("HF_TOKEN"),
    )
    print(f"\nBuilt open-license Latxa v2 corpus in {out_dir}:")
    print(f"  total: {stats['total_corpus_bytes']/1e9:.3f} GB "
          f"(train {stats['train_bytes']/1e9:.3f} GB · dev {stats['dev_bytes']/1e6:.1f} MB)")
    for est, c in stats["estratos"].items():
        print(f"  {est:12s} | train={c['train_docs']:8,} ({c['train_bytes']/1e6:7.1f} MB) | "
              f"dev={c['dev_docs']:6,} ({c['dev_bytes']/1e6:5.1f} MB) | "
              f"weight={stats['weights'][est]:.4f}")
    print("  licenses accepted:", stats["licenses_accepted"])
    print("  rejected summary :", stats["rejected"])


if __name__ == "__main__":
    main()
