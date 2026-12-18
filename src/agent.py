"""A LangGraph ReAct agent (Qwen 2.5 7B via Ollama) that fact-checks SciFact claims with a search tool."""
import json
import re

from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.prebuilt import create_react_agent

from search import search

LABELS = {"SUPPORTED", "REFUTED", "NOT ENOUGH INFO"}

SYSTEM = (
    "You are a careful scientific fact-checker. You are given a claim. "
    "Use the search_abstracts tool (at most 3 times, with short specific queries) to find evidence. "
    "Judge ONLY from the abstracts you retrieved, not from your own knowledge.\n"
    "When done, reply with ONLY a JSON object, no other text:\n"
    '{"label": "SUPPORTED" | "REFUTED" | "NOT ENOUGH INFO", '
    '"evidence_doc_ids": ["<doc_id>", ...], "reason": "<one sentence>"}\n'
    "Use NOT ENOUGH INFO if no retrieved abstract directly supports or contradicts the claim."
)


MAX_SEARCHES = 3
_calls = {"n": 0}  # searches made for the current claim


@tool
def search_abstracts(query: str) -> str:
    """Search ~5,000 scientific abstracts. Returns the 5 most relevant, each with doc_id, title and text."""
    _calls["n"] += 1
    if _calls["n"] > MAX_SEARCHES:
        return ("Search limit reached (3 searches). Do not search again. "
                "Give your final answer now as the JSON object.")
    results = search(query, k=5)
    return "\n\n".join(f"[doc_id: {r['doc_id']}] {r['title']}\n{r['text']}" for r in results)


llm = ChatOllama(model="qwen2.5:7b", temperature=0, num_ctx=16384)
agent = create_react_agent(llm, [search_abstracts], prompt=SYSTEM)


def check_claim(claim: str) -> dict:
    """Run the agent on one claim and return its label, cited evidence and search trace."""
    _calls["n"] = 0
    state = agent.invoke({"messages": [("user", f"Claim: {claim}")]},
                         config={"recursion_limit": 14})
    messages = state["messages"]
    tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
    retrieved = re.findall(r"\[doc_id: (\w+)\]", " ".join(m.content for m in tool_msgs))
    final = messages[-1].content
    try:
        out = json.loads(re.search(r"\{.*\}", final, re.S).group(0))
        label = str(out.get("label", "")).upper().strip()
        if label not in LABELS:
            label = "PARSE_ERROR"
    except Exception:
        out, label = {}, "PARSE_ERROR"
    return {"label": label,
            "evidence_doc_ids": [str(d) for d in out.get("evidence_doc_ids", [])],
            "reason": out.get("reason", ""),
            "n_searches": sum("Search limit reached" not in m.content for m in tool_msgs),
            "n_tool_calls": len(tool_msgs),
            "retrieved_doc_ids": sorted(set(retrieved)),
            "raw_final": final}


if __name__ == "__main__":
    claim = ("1,000 genomes project enables mapping of genetic sequence variation "
             "consisting of rare variants with larger penetrance effects than common variants.")
    print(json.dumps(check_claim(claim), indent=2))
