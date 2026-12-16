"""Run the fact-checking agent on a random sample of SciFact dev claims and save results as JSONL."""
import argparse
import json
import random
import time
from pathlib import Path

from agent import check_claim


def gold(claim):
    """Gold label and gold evidence doc ids from the original SciFact annotation."""
    ev = claim["evidence"]
    if not ev:
        return "NOT ENOUGH INFO", []
    first = next(iter(ev.values()))[0]["label"]
    return ("SUPPORTED" if first == "SUPPORT" else "REFUTED"), [str(d) for d in ev]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="results/agent_dev_sample.jsonl")
    args = p.parse_args()

    claims = [json.loads(l) for l in open("data/data/claims_dev.jsonl")]
    sample = random.Random(args.seed).sample(claims, args.n)

    out = Path(args.out)
    done = set()
    if out.exists():  # resume: skip claims already finished
        done = {json.loads(l)["id"] for l in out.open()}

    with out.open("a") as f:
        for i, c in enumerate(sample, 1):
            if c["id"] in done:
                continue
            g_label, g_docs = gold(c)
            t0 = time.time()
            pred = check_claim(c["claim"])
            row = {"id": c["id"], "claim": c["claim"], "gold_label": g_label,
                   "gold_doc_ids": g_docs, **pred, "seconds": round(time.time() - t0, 1)}
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(f"[{i}/{args.n}] id={c['id']} gold={g_label:16s} pred={pred['label']:16s} "
                  f"searches={pred['n_searches']} {row['seconds']}s")


if __name__ == "__main__":
    main()
