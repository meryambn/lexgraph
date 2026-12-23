"""Download the official English XHTML of the AI Act and build data/chunks.jsonl.

    python scripts/build_corpus.py

The text is fetched from the Publications Office of the EU by CELEX number
(32024R1689) with content negotiation; EUR-Lex HTML pages sit behind a bot filter.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

from lexgraph.parse import parse, save

ROOT = Path(__file__).resolve().parents[1]
URL = "http://publications.europa.eu/resource/celex/32024R1689"


def main() -> None:
    raw = ROOT / "data" / "raw" / "ai_act.xhtml"
    if not raw.exists():
        raw.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(URL, headers={"Accept": "application/xhtml+xml", "Accept-Language": "en"})
        with urllib.request.urlopen(req, timeout=120) as r:
            raw.write_bytes(r.read())
    chunks = parse(raw)
    save(chunks, ROOT / "data" / "chunks.jsonl")
    kinds: dict[str, int] = {}
    for c in chunks:
        kinds[c.kind] = kinds.get(c.kind, 0) + 1
    print(len(chunks), "chunks", kinds, "units:", len({c.unit for c in chunks}),
          "ref edges:", sum(len(c.refs) for c in chunks))


if __name__ == "__main__":
    main()
