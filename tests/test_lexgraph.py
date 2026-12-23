import json
from pathlib import Path

import numpy as np
import pytest

from lexgraph.parse import _expand, extract_refs, load, roman_to_int
from lexgraph.retrieval import BM25, CitationGraph, metrics, rrf

ROOT = Path(__file__).resolve().parents[1]
CHUNKS = ROOT / "data" / "chunks.jsonl"


def test_roman_numerals():
    assert [roman_to_int(s) for s in ["I", "IV", "IX", "XIII", "XL"]] == [1, 4, 9, 13, 40]


def test_expand_ranges_and_lists():
    assert [n for n, _ in _expand("8 to 11")] == ["8", "9", "10", "11"]
    assert _expand("12(3) and 15") == [("12", "(3)"), ("15", "")]
    assert [n for n, _ in _expand("IV to VI", roman=True)] == ["IV", "V", "VI"]


def test_extract_refs_internal_vs_external():
    chapter_map = {("III", "2"): ["art_8", "art_9"]}
    paras = {"art_6.2"}
    text = ("as referred to in Article 6(2) and Annex III, in accordance with Article 5 of Regulation (EU) 2016/679, "
            "and the requirements set out in Chapter III, Section 2")
    refs = extract_refs(text, "art_26", chapter_map, paras)
    assert "art_6.2" in refs and "anx_III" in refs and "art_8" in refs and "art_9" in refs
    assert "art_5" not in refs  # reference to the GDPR, not to the AI Act


def test_self_references_are_dropped():
    assert extract_refs("pursuant to Article 26 and Article 27", "art_26", {}, set()) == ["art_27"]


def test_bm25_prefers_matching_document():
    bm = BM25(["technical documentation annex", "fines and penalties", "human oversight"])
    assert int(np.argmax(bm.scores("penalties for infringements"))) == 1


def test_rrf_rewards_agreement():
    a, b = np.array([3.0, 2.0, 1.0]), np.array([1.0, 3.0, 2.0])
    assert int(np.argmax(rrf([a, b]))) == 1


def test_metrics():
    m = metrics(["art_6", "anx_I", "anx_III"], ["art_6", "anx_III"])
    assert m["recall@3"] == 1.0 and m["complete@3"] == 1.0 and m["mrr"] == 1.0
    assert metrics(["x", "art_6"], ["art_6"])["mrr"] == 0.5


@pytest.mark.skipif(not CHUNKS.exists(), reason="parsed corpus not available")
def test_parsed_corpus_structure():
    chunks = load(CHUNKS)
    units = {c.unit for c in chunks}
    assert len([u for u in units if u.startswith("art_")]) == 113
    assert len([u for u in units if u.startswith("anx_")]) == 13
    assert sum(c.kind == "definition" for c in chunks) == 68
    by = {c.id: c for c in chunks}
    assert "anx_IV" in by["art_11.1"].refs  # technical documentation -> Annex IV
    assert "anx_III" in by["art_6.2"].refs
    g = CitationGraph(chunks)
    assert np.allclose(g.P.sum(1)[g.W.sum(1) > 0], 1.0)


@pytest.mark.skipif(not CHUNKS.exists(), reason="parsed corpus not available")
def test_manual_gold_labels_are_grounded_in_text():
    chunks = load(CHUNKS)
    text = {}
    for c in chunks:
        text[c.unit] = text.get(c.unit, "") + " " + c.title + " " + c.text
    for line in (ROOT / "data" / "questions_manual.jsonl").read_text(encoding="utf-8").splitlines():
        q = json.loads(line)
        assert set(q["gold"]) == set(q["evidence"])
        for unit, phrase in q["evidence"].items():
            assert phrase.lower() in text[unit].lower(), (q["id"], unit, phrase)
