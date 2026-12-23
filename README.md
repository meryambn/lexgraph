# LexGraph — Citation-Graph Retrieval for Multi-Provision Questions on the EU AI Act

Regulatory questions rarely have their answer in one place. **LexGraph** parses the official text of the **EU AI Act** (Regulation (EU) 2024/1689) into passages plus the *explicit cross-reference graph* the legislator wrote. It then tests whether walking that graph helps a RAG system retrieve **all** the provisions an answer needs.

📄 Paper: [`paper/lexgraph.pdf`](paper/lexgraph.pdf) · Code: MIT

## Key findings (40 hand-written test questions, 27 multi-provision)

| Retriever | Complete@10 | multi-provision | MRR | nDCG@10 |
|---|---:|---:|---:|---:|
| BM25 | 0.775 | 0.704 | 0.827 | 0.772 |
| Dense (bge-m3) | 0.800 | 0.741 | 0.822 | 0.779 |
| Hybrid (RRF) | 0.750 | 0.667 | 0.876 | 0.806 |
| **Hybrid + 1-hop citation expansion** | **0.850** | **0.815** | **0.908** | 0.843 |
| **Hybrid + personalised PageRank** | **0.850** | 0.778 | 0.900 | **0.849** |

- Graph re-ranking completes 4 more questions than hybrid retrieval and breaks none.
- **Reported honestly:** with 40 questions, 4 wins and 0 losses is *not* significant on its own (exact sign test p = 0.125). The 160-question synthetic dev set agrees (11/0, p = 0.001), but it is biased towards graph methods. PPR's nDCG@10 gain (+0.043, 95 % CI [0.011, 0.080]) is significant.
- **Explicit references carry the signal.** Defined-term links add noise, and reverse ("is cited by") edges improve ranking.
- **End to end** (Qwen2.5-7B): the answers cite at most one provision outside their context, so they are faithful. They are also incomplete: about **20 % of the relevant provisions given to the model go uncited**. Generation is now as much a bottleneck as retrieval.

![complete@10](paper/figures/complete.png)

## The corpus

`data/chunks.jsonl` holds 804 passages: 518 article paragraphs, 68 definitions, 180 recitals and 38 annex passages. They are grouped into 306 citable units (`art_6`, `anx_III`, `rct_12`), linked by **763 cross-reference edges** and 2,069 defined-term edges. The parser:

- resolves single references, lists and ranges ("Articles 8 to 15"), and chapter/section references;
- drops references to *other* legal acts ("Article 5 of Regulation (EU) 2016/679").

`data/questions_manual.jsonl` holds the 40 test questions. Each has gold units and an evidence phrase per unit, and a unit test checks every phrase against the official text. `data/questions_synthetic.jsonl` holds the 160 LLM-generated tuning questions.

## Reproduce

```bash
pip install -e ".[dev]"
python scripts/build_corpus.py            # official XHTML -> data/chunks.jsonl (+ graph)
pytest -q
# needs a local Ollama server with bge-m3 and qwen2.5:7b-instruct:
python scripts/make_synthetic.py          # dev questions (tuning only)
python scripts/run_eval.py --generate     # tune on dev, test once, end-to-end citations
python scripts/make_figures.py            # paper tables and figures
```

## Repository layout

```
lexgraph/parse.py       XHTML -> passages, units, reference and definition edges
lexgraph/retrieval.py   BM25, bge-m3 embeddings, RRF, citation graph, 1-hop and PPR re-ranking, metrics
scripts/                corpus build, synthetic questions, evaluation, figures
data/                   official text, parsed corpus, question sets
results/                per-question retrieval results, generated answers, summary
paper/                  LaTeX source and compiled PDF
```

## Limitations

The test set is small (40 questions, one author). The dev set is built from reference edges. Only one regulation in one language is covered, and answers are scored on their citations, not on legal correctness. This is a research prototype, not legal advice.

## Citation

```bibtex
@misc{benalia2026lexgraph,
  title  = {LexGraph: Citation-Graph Retrieval for Multi-Provision Questions on the EU AI Act},
  author = {Benalia, Meriem},
  year   = {2026},
  url    = {https://github.com/meryambn/lexgraph}
}
```
