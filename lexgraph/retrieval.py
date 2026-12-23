"""Retrievers over AI Act chunks: BM25, dense (BGE-M3), hybrid RRF, and
graph expansion over the explicit cross-reference graph."""

from __future__ import annotations

import hashlib
import json
import math
import re
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .parse import Chunk

STOP = set("""a an and are as at be by for from has have in is it its of on or shall such that the their this to
which with what who whom when where under any may must can do does how""".split())


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP]


def chunk_text(c: Chunk) -> str:
    return f"{c.title}. {c.text}"


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.toks = [tokenize(d) for d in docs]
        self.k1, self.b = k1, b
        self.avgdl = np.mean([len(t) for t in self.toks])
        df = Counter(w for t in self.toks for w in set(t))
        n = len(docs)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}
        self.tf = [Counter(t) for t in self.toks]
        self.len = np.array([len(t) for t in self.toks])

    def scores(self, query: str) -> np.ndarray:
        q = tokenize(query)
        s = np.zeros(len(self.toks))
        for i, tf in enumerate(self.tf):
            denom_norm = self.k1 * (1 - self.b + self.b * self.len[i] / self.avgdl)
            for w in q:
                f = tf.get(w)
                if f:
                    s[i] += self.idf[w] * f * (self.k1 + 1) / (f + denom_norm)
        return s


class OllamaEmbedder:
    """BGE-M3 dense embeddings through a local Ollama server, cached on disk."""

    def __init__(self, model: str = "bge-m3", host: str = "http://localhost:11434", cache: Path | None = None):
        self.model, self.host = model, host
        self.cache_path = cache
        self.cache: dict[str, list[float]] = {}
        if cache and cache.exists():
            self.cache = json.loads(cache.read_text())

    def _key(self, t: str) -> str:
        return hashlib.sha1((self.model + "|" + t).encode()).hexdigest()

    def embed(self, texts: list[str], batch: int = 16) -> np.ndarray:
        missing = [t for t in dict.fromkeys(texts) if self._key(t) not in self.cache]
        for i in range(0, len(missing), batch):
            part = missing[i: i + batch]
            body = json.dumps({"model": self.model, "input": part, "truncate": True}).encode()
            req = urllib.request.Request(self.host + "/api/embed", data=body, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=600) as r:
                embs = json.loads(r.read())["embeddings"]
            for t, e in zip(part, embs):
                self.cache[self._key(t)] = e
        if missing and self.cache_path:
            self.cache_path.write_text(json.dumps(self.cache))
        E = np.array([self.cache[self._key(t)] for t in texts], dtype=np.float32)
        return E / np.linalg.norm(E, axis=1, keepdims=True)


def rrf(score_lists: list[np.ndarray], k: int = 60) -> np.ndarray:
    out = np.zeros_like(score_lists[0], dtype=float)
    for s in score_lists:
        ranks = np.empty(len(s), dtype=int)
        ranks[np.argsort(-s)] = np.arange(len(s))
        out += 1.0 / (k + ranks + 1)
    return out


def minmax(x: np.ndarray) -> np.ndarray:
    lo, hi = x.min(), x.max()
    return (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)


class CitationGraph:
    """Weighted chunk graph from explicit references and defined-term usage."""

    def __init__(self, chunks: list[Chunk], w_ref: float = 1.0, w_rev: float = 0.5, w_def: float = 0.1):
        self.idx = {c.id: i for i, c in enumerate(chunks)}
        by_unit = defaultdict(list)
        for i, c in enumerate(chunks):
            by_unit[c.unit].append(i)
        n = len(chunks)
        W = np.zeros((n, n), dtype=np.float32)
        for i, c in enumerate(chunks):
            for r in c.refs:
                targets = [self.idx[r]] if r in self.idx else by_unit.get(r, [])
                for j in targets:
                    W[i, j] += w_ref / len(targets)
                    W[j, i] += w_rev / len(targets)
            for d in c.defs:
                j = self.idx[d]
                W[i, j] += w_def
                W[j, i] += w_def * 0.1
        np.fill_diagonal(W, 0)
        self.W = W
        deg = W.sum(1, keepdims=True)
        self.P = np.divide(W, deg, out=np.zeros_like(W), where=deg > 0)  # row-stochastic

    def ppr(self, personalization: np.ndarray, alpha: float = 0.5, iters: int = 30) -> np.ndarray:
        s = personalization / personalization.sum()
        p = s.copy()
        for _ in range(iters):
            p = alpha * s + (1 - alpha) * (self.P.T @ p)
        return p


class Retriever:
    """All retrieval methods share BM25 + dense scores; graph methods re-rank hybrid seeds."""

    METHODS = ("bm25", "dense", "hybrid", "hybrid+1hop", "hybrid+ppr")

    def __init__(self, chunks: list[Chunk], embedder: OllamaEmbedder, graph_kw: dict | None = None):
        self.chunks = chunks
        self.units = [c.unit for c in chunks]
        self.bm25 = BM25([chunk_text(c) for c in chunks])
        self.embedder = embedder
        self.E = embedder.embed([chunk_text(c) for c in chunks])
        self.graph = CitationGraph(chunks, **(graph_kw or {}))
        self.params = dict(seeds=10, alpha=0.5, gamma=0.5, delta=0.5)

    def scores(self, query: str, method: str, qvec: np.ndarray | None = None) -> np.ndarray:
        b = self.bm25.scores(query)
        if method == "bm25":
            return b
        d = self.E @ (qvec if qvec is not None else self.embedder.embed([query])[0])
        if method == "dense":
            return d
        h = rrf([b, d])
        if method == "hybrid":
            return h
        p = self.params
        top = np.argsort(-h)[: p["seeds"]]
        seed = np.zeros_like(h)
        seed[top] = minmax(h)[top] + 1e-6
        if method == "hybrid+1hop":
            neigh = (self.graph.W[top] > 0).astype(float) * seed[top, None]  # inherit the best seed's strength
            boost = neigh.max(axis=0)
            return minmax(h) + p["delta"] * boost
        if method == "hybrid+ppr":
            pr = self.graph.ppr(seed, alpha=p["alpha"])
            return (1 - p["gamma"]) * minmax(h) + p["gamma"] * minmax(pr)
        raise ValueError(method)

    def rank_units(self, scores: np.ndarray, k: int = 10) -> list[str]:
        out, seen = [], set()
        for i in np.argsort(-scores):
            u = self.units[i]
            if u not in seen:
                seen.add(u)
                out.append(u)
                if len(out) == k:
                    break
        return out

    def top_chunks(self, scores: np.ndarray, k: int = 8) -> list[Chunk]:
        return [self.chunks[i] for i in np.argsort(-scores)[:k]]


def metrics(ranked: list[str], gold: list[str]) -> dict[str, float]:
    g = set(gold)
    out = {}
    for k in (3, 5, 10):
        hit = len(g & set(ranked[:k]))
        out[f"recall@{k}"] = hit / len(g)
        out[f"complete@{k}"] = float(hit == len(g))
    rr = 0.0
    for i, u in enumerate(ranked):
        if u in g:
            rr = 1.0 / (i + 1)
            break
    out["mrr"] = rr
    dcg = sum(1 / math.log2(i + 2) for i, u in enumerate(ranked[:10]) if u in g)
    idcg = sum(1 / math.log2(i + 2) for i in range(min(len(g), 10)))
    out["ndcg@10"] = dcg / idcg
    return out
