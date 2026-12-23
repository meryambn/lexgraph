"""Parse the official XHTML of Regulation (EU) 2024/1689 (the AI Act) into
retrievable chunks and an explicit cross-reference graph.

Chunks: one per numbered paragraph of an article, one per definition of
Article 3, one per recital, and annexes split into ~180-word passages.
Each chunk belongs to a *unit* (``art_6``, ``anx_III``, ``rct_12``), which is
the granularity at which retrieval is evaluated.

Edges (chunk -> unit or chunk -> chunk):
* ``ref``  explicit references: "Article 6(2)", "Articles 8 to 15",
           "Annex III", "Chapter III, Section 2"; references to other legal
           acts ("Article 5 of Regulation (EU) 2016/679") are ignored.
* ``def``  use of a term defined in Article 3 -> that definition chunk.
"""

from __future__ import annotations

import json
import re
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path

from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

ROMAN = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100}


def roman_to_int(s: str) -> int:
    total, prev = 0, 0
    for ch in reversed(s):
        v = ROMAN[ch]
        total += -v if v < prev else v
        prev = max(prev, v)
    return total


def clean(text: str) -> str:
    return " ".join(text.replace("\xa0", " ").split())


@dataclass
class Chunk:
    id: str
    unit: str
    kind: str  # article | definition | annex | recital
    title: str
    text: str
    chapter: str = ""
    section: str = ""
    refs: list[str] = field(default_factory=list)  # unit or chunk ids
    defs: list[str] = field(default_factory=list)  # definition chunk ids


EXTERNAL = re.compile(
    r"^\s*(?:\([^)]*\)\s*)*(?:,?\s*(?:first|second|third|fourth)\s+subparagraph,?)?\s*"
    r"(?:of|in)\s+(?:Regulation|Directive|Decision|the\s+Treaty|the\s+Charter|Council|Commission|TFEU|TEU|that)",
    re.I,
)
ART_LIST = re.compile(r"\bArticles?\s+((?:\d+(?:\(\w+\))*(?:\s*(?:,|and|or|to)\s*)?)+)", re.I)
ANX_LIST = re.compile(r"\bAnnex(?:es)?\s+((?:[IVXL]+\b(?:\s*(?:,|and|or|to)\s*)?)+)")
CHAPTER = re.compile(r"\bChapter\s+([IVXL]+)\b(?:,?\s*Section\s+(\d+))?")


def _expand(tokens: str, roman: bool = False) -> list[tuple[str, str]]:
    """'8 to 10, 12(3) and 15' -> [('8',''),('9',''),('10',''),('12','(3)'),('15','')]"""
    out: list[tuple[str, str]] = []
    parts = re.split(r"\s*(,|\band\b|\bor\b|\bto\b)\s*", tokens.strip())
    pending_range = False
    for p in parts:
        if p in (",", "and", "or", ""):
            continue
        if p == "to":
            pending_range = True
            continue
        m = re.match(r"([IVXL]+)$" if roman else r"(\d+)((?:\(\w+\))*)$", p)
        if not m:
            continue
        num, para = m.group(1), (m.group(2) if not roman else "")
        if pending_range and out:
            lo = roman_to_int(out[-1][0]) if roman else int(out[-1][0])
            hi = roman_to_int(num) if roman else int(num)
            for k in range(lo + 1, hi):
                out.append((_int_to_roman(k) if roman else str(k), ""))
        out.append((num, para))
        pending_range = False
    return out


def _int_to_roman(n: int) -> str:
    vals = [(50, "L"), (40, "XL"), (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")]
    s = ""
    for v, r in vals:
        while n >= v:
            s += r
            n -= v
    return s


def extract_refs(text: str, self_unit: str, chapter_map: dict[tuple[str, str], list[str]],
                 para_ids: set[str]) -> list[str]:
    refs: list[str] = []
    for m in ART_LIST.finditer(text):
        if EXTERNAL.match(text[m.end(): m.end() + 80]):
            continue
        for num, para in _expand(m.group(1)):
            unit = f"art_{num}"
            first = re.match(r"\((\d+)\)", para or "")
            cid = f"{unit}.{first.group(1)}" if first else None
            refs.append(cid if cid in para_ids else unit)
    for m in ANX_LIST.finditer(text):
        if EXTERNAL.match(text[m.end(): m.end() + 80]):
            continue
        refs.extend(f"anx_{num}" for num, _ in _expand(m.group(1), roman=True))
    for m in CHAPTER.finditer(text):
        if EXTERNAL.match(text[m.end(): m.end() + 80]):
            continue
        refs.extend(chapter_map.get((m.group(1), m.group(2) or ""), []))
    seen, out = set(), []
    for r in refs:
        base = r.split(".")[0]
        if base != self_unit and r not in seen:
            seen.add(r)
            out.append(r)
    return out


def parse(xhtml_path: Path) -> list[Chunk]:
    soup = BeautifulSoup(Path(xhtml_path).read_bytes(), "lxml")
    chunks: list[Chunk] = []
    chapter_map: dict[tuple[str, str], list[str]] = {}

    # ----------------------------------------------------------- recitals
    for div in soup.find_all("div", id=re.compile(r"^rct_\d+$")):
        txt = clean(div.get_text(" "))
        txt = re.sub(r"^\(\d+\)\s*", "", txt)
        chunks.append(Chunk(div["id"], div["id"], "recital", f"Recital {div['id'][4:]}", txt))

    # ----------------------------------------------------------- articles
    for div in soup.find_all("div", id=re.compile(r"^art_\d+$")):
        unit = div["id"]
        num = unit[4:]
        sub = div.find("p", class_="oj-sti-art")
        title = f"Article {num}" + (f": {clean(sub.get_text())}" if sub else "")
        chap = sec = ""
        for parent in div.parents:
            pid = parent.get("id", "") if hasattr(parent, "get") else ""
            m = re.match(r"^cpt_([IVXL]+)(?:\.sct_(\d+))?$", pid or "")
            if m:
                chap = chap or m.group(1)
                sec = sec or (m.group(2) or "")
        chapter_map.setdefault((chap, ""), []).append(unit)
        if sec:
            chapter_map.setdefault((chap, sec), []).append(unit)
        if num == "3":  # definitions: one chunk per numbered point
            body = clean(" ".join(t.get_text(" ") for t in div.find_all("table")))
            for m in re.finditer(r"\((\d+)\)\s*(.+?)(?=\(\d+\)\s*[‘']|$)", body):
                chunks.append(Chunk(f"art_3.def_{m.group(1)}", unit, "definition", title, clean(m.group(2)), chap, sec))
            continue
        paras = div.find_all("div", id=re.compile(r"^\d{3}\.\d{3}$"), recursive=False)
        if paras:
            for p in paras:
                k = int(p["id"].split(".")[1])
                chunks.append(Chunk(f"{unit}.{k}", unit, "article", title, clean(p.get_text(" ")), chap, sec))
        else:
            texts = [clean(p.get_text(" ")) for p in div.find_all(["p", "table"], recursive=False)
                     if "oj-ti-art" not in (p.get("class") or [])]
            body = " ".join(t for t in texts if t)
            chunks.append(Chunk(f"{unit}.1", unit, "article", title, body, chap, sec))

    # ------------------------------------------------------------- annexes
    for div in soup.find_all("div", id=re.compile(r"^anx_[IVXL]+$")):
        unit = div["id"]
        blocks = [e for e in div.find_all(["p", "table"]) if e.find_parent("table") is None]
        ps = [t for t in (clean(e.get_text(" ")) for e in blocks) if t]
        title = " ".join(ps[:2])
        words, buf, k = [], [], 0
        for t in ps[2:]:
            buf.append(t)
            words += t.split()
            if len(words) >= 180:
                chunks.append(Chunk(f"{unit}.c{k}", unit, "annex", title, " ".join(buf)))
                buf, words, k = [], [], k + 1
        if buf:
            chunks.append(Chunk(f"{unit}.c{k}", unit, "annex", title, " ".join(buf)))

    # --------------------------------------------------------------- edges
    para_ids = {c.id for c in chunks}
    for c in chunks:
        c.refs = extract_refs(c.text, c.unit, chapter_map, para_ids)
    defs = {}
    for c in chunks:
        if c.kind == "definition":
            m = re.match(r"[‘']([^’']+)[’']", c.text)
            if m:
                defs[m.group(1).lower()] = c.id
    patterns = {term: re.compile(r"\b" + re.escape(term) + r"s?\b", re.I) for term in defs}
    for c in chunks:
        if c.kind == "definition":
            continue
        c.defs = [cid for term, cid in defs.items() if patterns[term].search(c.text)]
    return chunks


def save(chunks: list[Chunk], path: Path) -> None:
    path.write_text("\n".join(json.dumps(asdict(c), ensure_ascii=False) for c in chunks), encoding="utf-8")


def load(path: Path) -> list[Chunk]:
    return [Chunk(**json.loads(line)) for line in Path(path).read_text(encoding="utf-8").splitlines()]
