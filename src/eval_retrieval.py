"""Evaluate SciFact retrieval runs, test significance, and write a results table."""
import subprocess
import sys
from pathlib import Path

import pandas as pd
from scipy import stats

QRELS = "beir-v1.0.0-scifact-test"
RUNS = {
    "BM25": "runs/run.scifact.bm25.txt",
    "BGE-base (dense)": "runs/run.scifact.bge.txt",
    "Hybrid (RRF: BM25 + BGE)": "runs/run.scifact.rrf.txt",
}
METRICS = {"ndcg_cut.10": "ndcg_cut_10", "recall.100": "recall_100"}


def per_query(run_file, metric):
    """Return a Series of per-claim scores (index = claim id) from trec_eval -q."""
    out = subprocess.run(
        [sys.executable, "-m", "pyserini.eval.trec_eval", "-c", "-q",
         "-m", metric, QRELS, run_file],
        capture_output=True, text=True, check=True,
    ).stdout
    name = METRICS[metric]
    scores = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[0] == name and parts[1] != "all":
            scores[parts[1]] = float(parts[2])
    return pd.Series(scores)


def main():
    ndcg = {m: per_query(f, "ndcg_cut.10") for m, f in RUNS.items()}
    recall = {m: per_query(f, "recall.100") for m, f in RUNS.items()}

    rows = []
    for m in RUNS:
        rows.append({"Method": m, "nDCG@10": ndcg[m].mean(),
                     "Recall@100": recall[m].mean(), "Claims": len(ndcg[m])})
    table = pd.DataFrame(rows)

    # Paired t-tests on per-claim nDCG@10 (same 300 claims for every system)
    tests = []
    for a, b in [("BGE-base (dense)", "BM25"),
                 ("Hybrid (RRF: BM25 + BGE)", "BGE-base (dense)")]:
        x, y = ndcg[a].align(ndcg[b], join="inner")
        t, p = stats.ttest_rel(x, y)
        tests.append((a, b, (x - y).mean(), p))

    lines = ["| Method | nDCG@10 | Recall@100 |", "|---|---|---|"]
    for _, r in table.iterrows():
        lines.append(f"| {r['Method']} | {r['nDCG@10']:.4f} | {r['Recall@100']:.4f} |")
    lines += ["", "Paired t-test on per-claim nDCG@10 (300 SciFact test claims):", ""]
    for a, b, diff, p in tests:
        lines.append(f"- {a} vs {b}: difference {diff:+.4f}, p = {p:.4f}")

    Path("results").mkdir(exist_ok=True)
    Path("results/retrieval.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
