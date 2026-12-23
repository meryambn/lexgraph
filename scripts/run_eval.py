"""Evaluate retrieval methods on the AI Act question sets.

Protocol: graph hyper-parameters are tuned on the synthetic *development* set
only; the hand-written *test* set (gold provisions verified against the
official text) is used once, for reporting.

    python scripts/run_eval.py               # retrieval experiments
    python scripts/run_eval.py --generate    # + end-to-end answers with citations
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
import urllib.request
from pathlib import Path

import numpy as np

from lexgraph.parse import load
from lexgraph.retrieval import OllamaEmbedder, Retriever, metrics

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def evaluate(R: Retriever, qs: list[dict], qv: np.ndarray, method: str) -> list[dict]:
    out = []
    for i, q in enumerate(qs):
        ranked = R.rank_units(R.scores(q["question"], method, qv[i]), k=10)
        out.append({"id": q["id"], "method": method, "hops": q["hops"], "ranked": ranked, **metrics(ranked, q["gold"])})
    return out


def mean(rows: list[dict], key: str) -> float:
    return float(np.mean([r[key] for r in rows]))


def boot(x: np.ndarray, n: int = 5000, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    m = x[rng.integers(len(x), size=(n, len(x)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def tune(R: Retriever, dev: list[dict], dv: np.ndarray) -> dict:
    best = {}
    grid_ppr = itertools.product([5, 10, 20], [0.3, 0.5, 0.7], [0.3, 0.5, 0.7])
    scores = []
    for seeds, alpha, gamma in grid_ppr:
        R.params.update(seeds=seeds, alpha=alpha, gamma=gamma)
        scores.append((mean(evaluate(R, dev, dv, "hybrid+ppr"), "ndcg@10"), seeds, alpha, gamma))
    s, seeds, alpha, gamma = max(scores)
    best.update(ppr_seeds=seeds, alpha=alpha, gamma=gamma, ppr_dev_ndcg=s)
    scores = []
    for seeds, delta in itertools.product([5, 10, 20], [0.25, 0.5, 1.0]):
        R.params.update(seeds=seeds, delta=delta)
        scores.append((mean(evaluate(R, dev, dv, "hybrid+1hop"), "ndcg@10"), seeds, delta))
    s, seeds, delta = max(scores)
    best.update(hop_seeds=seeds, delta=delta, hop_dev_ndcg=s)
    return best


def run_method(R: Retriever, qs, qv, method: str, best: dict) -> list[dict]:
    if method == "hybrid+ppr":
        R.params.update(seeds=best["ppr_seeds"], alpha=best["alpha"], gamma=best["gamma"])
    elif method == "hybrid+1hop":
        R.params.update(seeds=best["hop_seeds"], delta=best["delta"])
    return evaluate(R, qs, qv, method)


ANSWER_PROMPT = """You are an expert on the EU AI Act (Regulation (EU) 2024/1689). Answer the question using ONLY the
provisions below. Cite every provision you use in square brackets exactly as labelled, e.g. [Article 11] or [Annex IV].

{context}

Question: {question}
Answer (3-6 sentences, with citations):"""


def label(unit: str) -> str:
    kind, num = unit.split("_", 1)
    return {"art": "Article", "anx": "Annex", "rct": "Recital"}[kind] + " " + num


def cited_units(text: str) -> set[str]:
    out = set()
    for kind, num in re.findall(r"\[(Article|Annex|Recital)\s+([0-9]+|[IVXL]+)", text):
        out.add({"Article": "art", "Annex": "anx", "Recital": "rct"}[kind] + "_" + num)
    return out


def generate(R: Retriever, qs, qv, method: str, best: dict, k_chunks: int = 8) -> list[dict]:
    if method == "hybrid+1hop":
        R.params.update(seeds=best["hop_seeds"], delta=best["delta"])
    rows = []
    for i, q in enumerate(qs):
        chunks = R.top_chunks(R.scores(q["question"], method, qv[i]), k=k_chunks)
        ctx = "\n\n".join(f"[{label(c.unit)}] {c.title}\n{c.text[:1200]}" for c in chunks)
        body = {"model": "qwen2.5:7b-instruct", "stream": False, "options": {"temperature": 0, "seed": 0, "num_ctx": 8192},
                "messages": [{"role": "user", "content": ANSWER_PROMPT.format(context=ctx, question=q["question"])}]}
        req = urllib.request.Request("http://localhost:11434/api/chat", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            ans = json.loads(r.read())["message"]["content"]
        cited, gold = cited_units(ans), set(q["gold"])
        rows.append({"id": q["id"], "method": method, "answer": ans, "cited": sorted(cited),
                     "context_units": sorted({c.unit for c in chunks}),
                     "cite_recall": len(cited & gold) / len(gold),
                     "cite_precision": len(cited & gold) / len(cited) if cited else 0.0,
                     "context_complete": float(gold <= {c.unit for c in chunks})})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--generate", action="store_true")
    a = ap.parse_args()
    RES.mkdir(exist_ok=True)
    chunks = load(ROOT / "data/chunks.jsonl")
    emb = OllamaEmbedder(cache=ROOT / "data/emb_cache.json")
    R = Retriever(chunks, emb)
    test = read(ROOT / "data/questions_manual.jsonl")
    dev = read(ROOT / "data/questions_synthetic.jsonl")
    tv = emb.embed([q["question"] for q in test])
    dv = emb.embed([q["question"] for q in dev])

    best = tune(R, dev, dv)
    print("tuned on dev:", best, flush=True)
    summary = {"tuned": best, "n_test": len(test), "n_dev": len(dev),
               "n_test_multihop": sum(q["hops"] > 1 for q in test), "graph": {
                   "chunks": len(chunks), "units": len({c.unit for c in chunks}),
                   "ref_edges": sum(len(c.refs) for c in chunks), "def_edges": sum(len(c.defs) for c in chunks)}}
    per_q = []
    for split, qs, qv in [("test", test, tv), ("dev", dev, dv)]:
        for m in Retriever.METHODS:
            rows = run_method(R, qs, qv, m, best)
            for r in rows:
                r["split"] = split
            per_q += rows
            for subset, sel in [("all", rows), ("multi", [r for r in rows if r["hops"] > 1]),
                                ("single", [r for r in rows if r["hops"] == 1])]:
                if not sel:
                    continue
                summary.setdefault(split, {}).setdefault(subset, {})[m] = {
                    k: {"mean": mean(sel, k), "ci": boot(np.array([r[k] for r in sel]))}
                    for k in ["recall@5", "complete@5", "recall@10", "complete@10", "mrr", "ndcg@10"]}
    # paired differences against hybrid on the test set
    base = {r["id"]: r for r in per_q if r["split"] == "test" and r["method"] == "hybrid"}
    for m in ["hybrid+1hop", "hybrid+ppr"]:
        for k in ["complete@10", "ndcg@10", "mrr"]:
            d = np.array([r[k] - base[r["id"]][k] for r in per_q if r["split"] == "test" and r["method"] == m])
            summary.setdefault("paired_vs_hybrid", {}).setdefault(m, {})[k] = {"mean": float(d.mean()), "ci": boot(d),
                                                                               "wins": int((d > 0).sum()),
                                                                               "losses": int((d < 0).sum())}
    # ablation: which edges matter? (test set, tuned PPR)
    for name, kw in [("refs only", dict(w_def=0.0)), ("no reverse edges", dict(w_rev=0.0)),
                     ("defs only", dict(w_ref=0.0, w_rev=0.0, w_def=0.1))]:
        R2 = Retriever.__new__(Retriever)
        R2.__dict__.update(R.__dict__)
        from lexgraph.retrieval import CitationGraph

        R2.graph = CitationGraph(chunks, **kw)
        R2.params = dict(R.params)
        for m in ["hybrid+1hop", "hybrid+ppr"]:
            rows = run_method(R2, test, tv, m, best)
            summary.setdefault("ablation", {}).setdefault(name, {})[m] = {
                k: mean(rows, k) for k in ["complete@10", "ndcg@10", "mrr"]}
    (RES / "per_question.jsonl").write_text("\n".join(json.dumps(r) for r in per_q))

    if a.generate:
        gen = []
        for m in ["hybrid", "hybrid+1hop"]:
            gen += generate(R, test, tv, m, best)
        (RES / "generation.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in gen), encoding="utf-8")
        for m in ["hybrid", "hybrid+1hop"]:
            g = [r for r in gen if r["method"] == m]
            summary.setdefault("generation", {})[m] = {k: mean(g, k) for k in ["cite_recall", "cite_precision",
                                                                               "context_complete"]}
    (RES / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ["tuned", "paired_vs_hybrid"]}, indent=2))


if __name__ == "__main__":
    main()
