"""Generate a synthetic development set with a local LLM (used only for tuning).

Multi-hop items come from explicit cross-reference edges A -> B: the model writes a
question whose answer needs both passages. Single-hop items come from single chunks.
Questions that mention article/annex numbers are discarded (they would be trivially
solvable by lexical matching).
"""

from __future__ import annotations

import json
import random
import re
import urllib.request
from pathlib import Path

from lexgraph.parse import load

ROOT = Path(__file__).resolve().parents[1]
MULTI = ("Passage 1 ({t1}):\n{p1}\n\nPassage 2 ({t2}):\n{p2}\n\nWrite ONE question that a compliance officer could ask "
         "about the EU AI Act whose complete answer requires information from BOTH passages. Do not mention article, "
         "annex, chapter or paragraph numbers. Output only the question.")
SINGLE = ("Passage ({t}):\n{p}\n\nWrite ONE question that a compliance officer could ask about the EU AI Act that "
          "this passage answers. Do not mention article, annex, chapter or paragraph numbers. Output only the question.")


def ask(prompt: str) -> str:
    body = {"model": "qwen2.5:7b-instruct", "stream": False, "messages": [{"role": "user", "content": prompt}],
            "options": {"temperature": 0.3, "seed": 1, "num_ctx": 8192}}  # same ctx as other jobs: avoids model reloads
    req = urllib.request.Request("http://localhost:11434/api/chat", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())["message"]["content"].strip().strip('"')


def main(n_multi: int = 120, n_single: int = 60) -> None:
    rng = random.Random(0)
    chunks = load(ROOT / "data/chunks.jsonl")
    by_id = {c.id: c for c in chunks}
    by_unit: dict[str, list] = {}
    for c in chunks:
        by_unit.setdefault(c.unit, []).append(c)
    edges, seen = [], set()
    for c in chunks:
        if c.kind not in ("article", "annex"):
            continue
        for r in c.refs:
            tgt = by_id[r] if r in by_id else (by_unit[r][0] if r in by_unit else None)
            if tgt is None or tgt.unit == c.unit or (c.unit, tgt.unit) in seen:
                continue
            seen.add((c.unit, tgt.unit))
            edges.append((c, tgt))
    rng.shuffle(edges)
    raw_path = ROOT / "data/synthetic_raw.jsonl"
    out = [json.loads(x) for x in raw_path.read_text(encoding="utf-8").splitlines()] if raw_path.exists() else []
    singles = [c for c in chunks if c.kind in ("article", "annex") and len(c.text) > 200]
    jobs = [(MULTI.format(t1=c.title, p1=c.text[:1500], t2=t.title, p2=t.text[:1500]), [c.unit, t.unit], 2)
            for c, t in edges[:n_multi]]
    jobs += [(SINGLE.format(t=c.title, p=c.text[:1500]), [c.unit], 1) for c in rng.sample(singles, n_single)]
    with raw_path.open("a", encoding="utf-8") as f:
        for prompt, gold, hops in jobs[len(out):]:
            item = {"question": ask(prompt), "gold": gold, "hops": hops, "source": "synthetic"}
            out.append(item)
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
            f.flush()
    bad = re.compile(r"\b(Article|Annex|Chapter)\s+([0-9]+|[IVX]+)\b|\bparagraph\s+\d", re.I)
    kept = [dict(q, id=f"s{i:03d}") for i, q in enumerate(out) if not bad.search(q["question"]) and q["question"].endswith("?")]
    (ROOT / "data/questions_synthetic.jsonl").write_text("\n".join(json.dumps(q, ensure_ascii=False) for q in kept),
                                                         encoding="utf-8")
    print(f"generated {len(out)}, kept {len(kept)}")


if __name__ == "__main__":
    main()
