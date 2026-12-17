"""Score agent results: label accuracy, macro-F1, evidence grounding and retrieval ceiling."""
import json
import sys
from collections import Counter

from sklearn.metrics import classification_report, f1_score

path = sys.argv[1] if len(sys.argv) > 1 else "results/agent_dev_sample.jsonl"
rows = [json.loads(l) for l in open(path)]
y_true = [r["gold_label"] for r in rows]
y_pred = [r["label"] for r in rows]

acc = sum(t == p for t, p in zip(y_true, y_pred)) / len(rows)
macro = f1_score(y_true, y_pred, average="macro",
                 labels=["SUPPORTED", "REFUTED", "NOT ENOUGH INFO"], zero_division=0)
majority = Counter(y_true).most_common(1)[0][1] / len(rows)

has_ev = [r for r in rows if r["gold_doc_ids"]]
retrieved_gold = sum(bool(set(r["gold_doc_ids"]) & set(r["retrieved_doc_ids"])) for r in has_ev)
cited_gold = sum(bool(set(r["gold_doc_ids"]) & set(r["evidence_doc_ids"])) for r in has_ev)
right_label_wrong_ev = sum(r["label"] == r["gold_label"] and
                           not (set(r["gold_doc_ids"]) & set(r["evidence_doc_ids"])) for r in has_ev)

print(f"Claims: {len(rows)}   gold labels: {dict(Counter(y_true))}")
print(f"Accuracy: {acc:.3f}   (always-majority baseline: {majority:.3f})")
print(f"Macro-F1: {macro:.3f}")
print(f"Parse errors: {y_pred.count('PARSE_ERROR')}")
print(f"Mean searches per claim: {sum(r['n_searches'] for r in rows)/len(rows):.2f}")
print(f"Mean seconds per claim: {sum(r['seconds'] for r in rows)/len(rows):.1f}")
print(f"Claims with gold evidence: {len(has_ev)}")
print(f"  gold evidence retrieved by the agent: {retrieved_gold}/{len(has_ev)}")
print(f"  gold evidence cited by the agent:     {cited_gold}/{len(has_ev)}")
print(f"  right label but wrong evidence:       {right_label_wrong_ev}/{len(has_ev)}")
print()
print(classification_report(y_true, y_pred, labels=["SUPPORTED", "REFUTED", "NOT ENOUGH INFO"], zero_division=0))
