# rag-eval-lab

Retrieval-augmented claim verification on **SciFact**, with honest evaluation of every stage: retrieval, answers, and the LLM judges that grade them.

Built and run entirely on a MacBook (16 GB, CPU only) with [Pyserini](https://github.com/castorini/pyserini) and local LLMs via [Ollama](https://ollama.com).

## Why

Leaderboards often report one number. In my MSc dissertation (University of Glasgow) I found that LLM judges which agree with each other can still share blind spots, and that pipeline errors can silently change results. This project applies the same habits to a public dataset: reproduce baselines exactly, test whether differences are real, and check the judge before trusting it.

## Plan

| Phase | What | Status |
|---|---|---|
| 1 | Retrieval baselines: BM25, dense (BGE), hybrid (RRF), with significance tests | ✅ Done |
| 2 | LangChain agent with a search tool (Qwen 2.5 7B via Ollama) that labels claims SUPPORTED / REFUTED / NOT ENOUGH INFO | 🟡 First results (20 claims) |
| 3 | Answer accuracy vs gold labels + LLM faithfulness judge validated against my own labels (Cohen's κ) | ⏳ |
| 4 | Near-miss stress test: do judges catch answers with one false detail? | ⏳ |
| 5 | Streamlit demo + Docker | ⏳ |

## Phase 1 results: retrieval on SciFact (300 test claims)

| Method | nDCG@10 | Recall@100 |
|---|---|---|
| BM25 (Pyserini prebuilt, flat) | 0.6789 | 0.9253 |
| BGE-base-en-v1.5 (dense) | 0.7408 | 0.9667 |
| Hybrid (RRF of BM25 + BGE) | 0.7420 | 0.9767 |

Paired t-tests on per-claim nDCG@10:
- **BGE vs BM25: +0.062, p = 0.0003** — a real improvement from semantic matching.
- **Hybrid vs BGE: +0.001, p = 0.92** — not significant; fusion adds recall but no reliable top-10 gain on SciFact.

BM25 and BGE scores reproduce Pyserini's published BEIR numbers exactly.

### Reproduce

```bash
python -m pyserini.search.lucene --index beir-v1.0.0-scifact.flat --topics beir-v1.0.0-scifact-test \
  --output runs/run.scifact.bm25.txt --output-format trec --hits 1000 --bm25 --remove-query
python -m pyserini.search.faiss --index beir-v1.0.0-scifact.bge-base-en-v1.5 --topics beir-v1.0.0-scifact-test \
  --encoder-class auto --encoder BAAI/bge-base-en-v1.5 --l2-norm \
  --query-prefix "Represent this sentence for searching relevant passages:" \
  --output runs/run.scifact.bge.txt --hits 1000 --remove-query
python -m pyserini.fusion --runs runs/run.scifact.bm25.txt runs/run.scifact.bge.txt \
  --output runs/run.scifact.rrf.txt --method rrf --rrf.k 60 --depth 1000 --k 1000
python src/eval_retrieval.py
```

## Notes

Built with AI assistance for code scaffolding; experimental design, runs and analysis are my own.

Dhruv Gupta · MSc Data Science, University of Glasgow · [LinkedIn](https://www.linkedin.com/in/dhruv-gupta-ds)

## Phase 2 (first results): fact-checking agent on 20 SciFact claims

A LangGraph ReAct agent (Qwen 2.5 7B, temperature 0, local via Ollama) with one tool: BGE search returning 5 abstracts per call (up to 3 calls). k was chosen from data: BGE Recall@5 = 0.82, Recall@10 = 0.87, so ~8% of evidence is never retrievable even at k = 20.

| Metric (20 random dev claims, seed 42) | Value |
|---|---|
| Accuracy (always-SUPPORTED baseline: 0.40) | 0.55 |
| Macro-F1 | 0.51 |
| Recall: SUPPORTED / REFUTED / NOT ENOUGH INFO | 0.88 / 0.33 / 0.33 |
| Gold evidence retrieved / cited | 14/14 / 12/14 |
| Parse errors | 1 |
| Mean searches · seconds per claim | 2.1 · 25 s |

**What the errors show** (all 9 read by hand):
- **Retrieval is not the bottleneck:** the agent retrieved the gold evidence for every claim that had it; errors come from reading it.
- **Yes-bias:** SUPPORTED recall 0.88 vs 0.33 for the other labels.
- **Absence of evidence treated as refutation** (2 claims) and **missed contradictions** (2).
- **One false detail missed:** e.g. claim 57 matches most of the abstract but states the opposite outcome ("delaying" degeneration); the agent labelled it SUPPORTED. This mirrors my dissertation finding that LLM judges accept answers carrying one false detail.
- **Over-claiming** from on-topic but non-decisive abstracts (2) and **1 format failure**.

Caveat: 20 claims gives roughly ±0.2 uncertainty on accuracy; a full 300-claim run is next.

```bash
caffeinate -i python src/run_agent.py --n 20
python src/score_agent.py
```

## Phase 2b: full SciFact dev set (300 claims)

| Metric | Value |
|---|---|
| Accuracy | 0.567 (always-majority baseline: 0.413) |
| Macro-F1 (3 labels) | 0.569 |
| Parse errors (no final answer; see v2) | 33 / 300 (11%) |
| Accuracy on parsed answers only | 0.637 (170 / 267) |
| Gold evidence retrieved by the agent | 177 / 188 (94%) |
| Gold evidence cited by the agent | 147 / 188 (78%) |
| Right label but wrong evidence | 12 / 188 (6%) |
| Mean searches / seconds per claim | 2.31 / 31.4 |

| Label | Precision | Recall | F1 |
|---|---|---|---|
| SUPPORTED | 0.61 | 0.77 | 0.68 |
| REFUTED | 0.55 | 0.44 | 0.49 |
| NOT ENOUGH INFO | 0.78 | 0.41 | 0.54 |

**Findings**
- Retrieval is not the bottleneck: the agent retrieves the gold abstract for 94% of claims.
- Errors come from reasoning and output format: the agent over-claims (NOT ENOUGH INFO recall 0.41 despite precision 0.78) and misses most refutations.
- 11% of answers were lost: first assumed to be invalid JSON, but the real cause is explained in Phase 2c below.

Full output: `results/agent_dev_all.txt`.

## Phase 2c: the "invalid JSON" was really a search-budget failure

Looking at the 33 failed answers showed that 32 were not malformed JSON at all: they were LangGraph's
"Sorry, need more steps" message. The prompt allowed at most 3 searches, but the agent made 4 or more
on 41 of 300 claims and ran out of steps before answering.

**Fix (v2):** enforce the limit in code. The search tool refuses after 3 calls and tells the agent to
answer; `recursion_limit` raised from 10 to 14. Prompt, model and retrieval unchanged (v1 is tagged `v1-agent`).
Checked first on 20 training claims (0 step-limit failures), then run once on dev.

| Metric (300 dev claims) | v1 | v2 |
|---|---|---|
| Accuracy | 0.567 | **0.630** |
| Macro-F1 | 0.569 | **0.606** |
| Step-limit failures | 32 | **1** |
| Parse errors | 33 | **3** |
| F1 SUPPORTED / REFUTED / NOT ENOUGH INFO | 0.68 / 0.49 / 0.54 | 0.72 / 0.56 / 0.53 |
| Claims with more than 3 real searches | 41 | **0** |

Paired comparison on the same claims: 267 identical outcomes (temperature 0), 19 claims right only in v2,
0 right only in v1; exact McNemar test p < 0.001. The model still *tried* to exceed the limit on 41 claims,
so the prompt alone never controlled it. **Prompts are requests; code is a guarantee.**

Next weakness: NOT ENOUGH INFO (F1 0.53), the agent still over-claims.

Reproduce: `python src/compare_runs.py results/agent_dev_all.jsonl results/agent_dev_v2.jsonl`
