"""Search tool: BGE dense retrieval over SciFact abstracts (Pyserini prebuilt indexes)."""
import json
from functools import lru_cache

from pyserini.encode import AutoQueryEncoder
from pyserini.search.faiss import FaissSearcher
from pyserini.search.lucene import LuceneSearcher

BGE_PREFIX = "Represent this sentence for searching relevant passages:"


@lru_cache(maxsize=1)
def _searchers():
    """Load the BGE query encoder, the dense index and the document store once."""
    encoder = AutoQueryEncoder("BAAI/bge-base-en-v1.5", pooling="cls",
                               l2_norm=True, prefix=BGE_PREFIX)
    dense = FaissSearcher.from_prebuilt_index("beir-v1.0.0-scifact.bge-base-en-v1.5", encoder)
    docs = LuceneSearcher.from_prebuilt_index("beir-v1.0.0-scifact.flat")
    return dense, docs


def search(query: str, k: int = 5):
    """Return the top-k abstracts for a query as dicts with id, score, title and text."""
    dense, docs = _searchers()
    results = []
    for hit in dense.search(query, k=k):
        raw = json.loads(docs.doc(hit.docid).raw())
        text = raw.get("text") or raw.get("contents", "")
        results.append({"doc_id": hit.docid, "score": round(float(hit.score), 4),
                        "title": raw.get("title", ""), "text": text})
    return results


if __name__ == "__main__":
    claim = ("1,000 genomes project enables mapping of genetic sequence variation "
             "consisting of rare variants with larger penetrance effects than common variants.")
    for r in search(claim):
        print(r["doc_id"], r["score"], "|", r["title"][:70])
