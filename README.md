# rag-eval-lab

Retrieval-augmented claim verification on **SciFact**, with honest evaluation of every stage: retrieval, answers, and the LLM judges that grade them.

Built and run entirely on a MacBook (16 GB, CPU only) with [Pyserini](https://github.com/castorini/pyserini) and local LLMs via [Ollama](https://ollama.com).

## Why

Leaderboards often report one number. In my MSc dissertation (University of Glasgow) I found that LLM judges which agree with each other can still share blind spots, and that pipeline errors can silently change results. This project applies the same habits to a public dataset: reproduce baselines exactly, test whether differences are real, and check the judge before trusting it.

## Plan

| Phase | What | Status |
|---|---|---|
| 1 | Retrieval baselines: BM25, dense (BGE), hybrid (RRF), with significance tests | ✅ Done |
| 2 | LangChain agent with a search tool (Qwen 2.5 7B via Ollama) that labels claims SUPPORTED / REFUTED | ⏳ |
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
