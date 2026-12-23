"""Tables and figures for the LexGraph paper from results/summary.json and results/per_question.jsonl."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES, FIG, TAB = ROOT / "results", ROOT / "paper" / "figures", ROOT / "paper" / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)
METHODS = ["bm25", "dense", "hybrid", "hybrid+1hop", "hybrid+ppr"]
NAMES = {"bm25": "BM25", "dense": "Dense (bge-m3)", "hybrid": "Hybrid (RRF)", "hybrid+1hop": "Hybrid + 1-hop expansion",
         "hybrid+ppr": "Hybrid + personalised PageRank"}
COL = {"bm25": "#bbbbbb", "dense": "#888888", "hybrid": "#1f77b4", "hybrid+1hop": "#ff7f0e", "hybrid+ppr": "#2ca02c"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def fmt(d: dict) -> str:
    return f"{d['mean']:.3f}"


def main() -> None:
    s = json.loads((RES / "summary.json").read_text())
    t = s["test"]

    # ------------------------------------------------------------ main table
    rows = []
    for m in METHODS:
        a, mu, si = t["all"][m], t["multi"][m], t["single"][m]
        rows.append(f"{NAMES[m]} & {fmt(a['recall@5'])} & {fmt(a['complete@10'])} & {fmt(mu['complete@10'])} & "
                    f"{fmt(si['complete@10'])} & {fmt(a['mrr'])} & {fmt(a['ndcg@10'])}" + r" \\")
    (TAB / "main.tex").write_text(
        "\\begin{tabular}{lrrrrrr}\n\\toprule\n & & \\multicolumn{3}{c}{Complete@10} & & \\\\\n"
        "Method & Recall@5 & all & multi-hop & single & MRR & nDCG@10 \\\\\n\\midrule\n" + "\n".join(rows)
        + "\n\\bottomrule\n\\end{tabular}\n")

    # ------------------------------------------------- paired differences
    rows = []
    for m, d in s["paired_vs_hybrid"].items():
        for k, v in d.items():
            rows.append(f"{NAMES[m]} & {k} & {v['mean']:+.3f} & [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}] & "
                        f"{v['wins']} / {v['losses']}" + r" \\")
    (TAB / "paired.tex").write_text(
        "\\begin{tabular}{llrrr}\n\\toprule\nMethod & Metric & $\\Delta$ vs.\\ hybrid & 95\\% CI & wins / losses \\\\\n"
        "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

    # -------------------------------------------------------------- ablation
    rows = []
    full = {m: {k: t["all"][m][k]["mean"] for k in ["complete@10", "ndcg@10", "mrr"]} for m in ["hybrid+1hop", "hybrid+ppr"]}
    for name, d in [("all edges", full)] + list(s["ablation"].items()):
        rows.append(f"{name} & " + " & ".join(f"{d[m]['complete@10']:.3f} & {d[m]['ndcg@10']:.3f}"
                                              for m in ["hybrid+1hop", "hybrid+ppr"]) + r" \\")
    (TAB / "ablation.tex").write_text(
        "\\begin{tabular}{lrrrr}\n\\toprule\n & \\multicolumn{2}{c}{1-hop expansion} & \\multicolumn{2}{c}{PPR} \\\\\n"
        "Graph edges & Complete@10 & nDCG@10 & Complete@10 & nDCG@10 \\\\\n\\midrule\n" + "\n".join(rows)
        + "\n\\bottomrule\n\\end{tabular}\n")

    # ------------------------------------------------------- generation table
    if "generation" in s:
        g = s["generation"]
        rows = [f"{NAMES[m]} & {g[m]['context_complete']:.3f} & {g[m]['cite_recall']:.3f} & {g[m]['cite_precision']:.3f}"
                + r" \\" for m in g]
        (TAB / "generation.tex").write_text(
            "\\begin{tabular}{lrrr}\n\\toprule\nRetriever & Context complete & Citation recall & Citation precision \\\\\n"
            "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

    # --------------------------------------------- figure: complete@k by hops
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.9), sharey=True)
    for ax, (split, title) in zip(axes, [("test", f"hand-written test set (n={s['n_test']})"),
                                         ("dev", f"synthetic dev set (n={s['n_dev']})")]):
        x = np.arange(2)
        for j, m in enumerate(METHODS):
            vals = [s[split][sub][m]["complete@10"] for sub in ["single", "multi"]]
            means = [v["mean"] for v in vals]
            err = np.array([[v["mean"] - v["ci"][0], v["ci"][1] - v["mean"]] for v in vals]).T
            ax.bar(x + (j - 2) * 0.16, means, 0.15, yerr=err, color=COL[m], label=NAMES[m], capsize=1.5,
                   error_kw={"lw": 0.6})
        ax.set_xticks(x, ["single-provision", "multi-provision"])
        ax.set_title(title, fontsize=8)
    axes[0].set_ylabel("Complete@10")
    axes[0].set_ylim(0, 1.05)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, fontsize=6, frameon=False, loc="upper center", ncol=5)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(FIG / "complete.pdf")
    fig.savefig(FIG / "complete.png", dpi=200)
    plt.close(fig)

    # --------------------------------------- figure: recall@k curves (test)
    pq = [json.loads(x) for x in (RES / "per_question.jsonl").read_text().splitlines()]
    gold = {q["id"]: set(q["gold"]) for q in map(json.loads, (ROOT / "data/questions_manual.jsonl").read_text(
        encoding="utf-8").splitlines())}
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    for m in METHODS:
        rr = [r for r in pq if r["split"] == "test" and r["method"] == m]
        ks = range(1, 11)
        ax.plot(ks, [np.mean([len(set(r["ranked"][:k]) & gold[r["id"]]) / len(gold[r["id"]]) for r in rr]) for k in ks],
                "-o", ms=2.5, color=COL[m], label=NAMES[m])
    ax.set_xlabel("k (provisions retrieved)")
    ax.set_ylabel("Recall@k (test)")
    ax.legend(fontsize=5.8, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "recall_at_k.pdf")
    fig.savefig(FIG / "recall_at_k.png", dpi=200)
    plt.close(fig)
    print(open(TAB / "main.tex").read())
    print(open(TAB / "paired.tex").read())
    print(open(TAB / "ablation.tex").read())
    if (TAB / "generation.tex").exists():
        print(open(TAB / "generation.tex").read())


if __name__ == "__main__":
    main()
