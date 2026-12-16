| Method | nDCG@10 | Recall@100 |
|---|---|---|
| BM25 | 0.6789 | 0.9253 |
| BGE-base (dense) | 0.7408 | 0.9667 |
| Hybrid (RRF: BM25 + BGE) | 0.7420 | 0.9767 |

Paired t-test on per-claim nDCG@10 (300 SciFact test claims):

- BGE-base (dense) vs BM25: difference +0.0619, p = 0.0003
- Hybrid (RRF: BM25 + BGE) vs BGE-base (dense): difference +0.0012, p = 0.9167
