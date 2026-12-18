"""Compare two agent runs on the same claims (paired)."""
import json, sys
from collections import Counter
from sklearn.metrics import f1_score
from scipy.stats import binomtest

LABELS = ["SUPPORTED", "REFUTED", "NOT ENOUGH INFO"]

def load(path):
    return {r["claim_id"] if "claim_id" in r else r["id"]: r
            for r in map(json.loads, open(path))}

a_path, b_path = sys.argv[1], sys.argv[2]
A, B = load(a_path), load(b_path)
ids = sorted(set(A) & set(B))
print(f"Claims in both runs: {len(ids)}\n")

def summary(R, name):
    rows = [R[i] for i in ids]
    yt = [r["gold_label"] for r in rows]; yp = [r["label"] for r in rows]
    acc = sum(t == p for t, p in zip(yt, yp)) / len(rows)
    f1 = f1_score(yt, yp, labels=LABELS, average="macro", zero_division=0)
    per = f1_score(yt, yp, labels=LABELS, average=None, zero_division=0)
    steps = sum(str(r.get("raw_final", "")).startswith("Sorry, need more steps") for r in rows)
    print(f"{name}: accuracy {acc:.3f} | macro-F1 {f1:.3f} | "
          f"step-limit failures {steps} | parse errors {yp.count('PARSE_ERROR')}")
    print("   F1 per label:", {l: round(x, 2) for l, x in zip(LABELS, per)})
    print("   real searches:", dict(sorted(Counter(r["n_searches"] for r in rows).items())))
    return [t == p for t, p in zip(yt, yp)]

ca = summary(A, "v1")
cb = summary(B, "v2")

# paired test: do the two runs differ on the same claims?
both = sum(a and b for a, b in zip(ca, cb)); only_a = sum(a and not b for a, b in zip(ca, cb))
only_b = sum(b and not a for a, b in zip(ca, cb)); neither = sum(not a and not b for a, b in zip(ca, cb))
print(f"\nRight in both: {both} | only v1 right: {only_a} | only v2 right: {only_b} | neither: {neither}")
print("McNemar exact p-value:", round(binomtest(only_b, only_a + only_b, 0.5).pvalue, 4))

was_broken = [i for i in ids if A[i]["label"] == "PARSE_ERROR"]
fixed_right = sum(B[i]["label"] == B[i]["gold_label"] for i in was_broken)
print(f"v1 failures now answered correctly by v2: {fixed_right} of {len(was_broken)}")
if "n_tool_calls" in next(iter(B.values())):
    print("v2 claims where the model tried to exceed the limit:",
          sum(B[i]["n_tool_calls"] > 3 for i in ids))
