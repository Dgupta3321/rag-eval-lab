"""Quick check of the agent on a random sample of SciFact TRAIN claims."""
import json, random, sys, time
from collections import Counter
from agent import check_claim

N = int(sys.argv[1]) if len(sys.argv) > 1 else 20
claims = [json.loads(l) for l in open("data/data/claims_train.jsonl")]
random.seed(42)
sample = random.sample(claims, N)

def gold_label(c):
    if not c["evidence"]:
        return "NOT ENOUGH INFO"
    first = next(iter(c["evidence"].values()))[0]["label"]
    return "SUPPORTED" if first == "SUPPORT" else "REFUTED"

rows = []
for i, c in enumerate(sample, 1):
    t = time.time()
    r = check_claim(c["claim"])
    r["gold_label"] = gold_label(c)
    r["seconds"] = round(time.time() - t, 1)
    rows.append(r)
    print(f"[{i}/{N}] gold={r['gold_label']:<16} pred={r['label']:<16} "
          f"searches={r['n_searches']} tool_calls={r['n_tool_calls']} {r['seconds']}s")

step_fail = sum(r["raw_final"].startswith("Sorry, need more steps") for r in rows)
print("\nStep-limit failures:", step_fail)
print("Parse errors:", sum(r["label"] == "PARSE_ERROR" for r in rows))
print("Real searches:", dict(Counter(r["n_searches"] for r in rows)))
print("Tried to exceed the limit:", sum(r["n_tool_calls"] > 3 for r in rows))
print("Accuracy (20 train claims, rough):",
      round(sum(r["label"] == r["gold_label"] for r in rows) / N, 2))
