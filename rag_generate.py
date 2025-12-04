# rag_generate.py
############## 6
"""
RAG generation: retrieve -> assemble prompt with citations -> generate
Requirements: openai (optional), retriever_faiss.py in same folder
Run:
  python rag_generate.py
Outputs an example response printed to console.
"""
import os, textwrap, json
from retriever_faiss import Retriever

# Optional: OpenAI generation path (fast & simple). If not available, fallback to extractive concat.
USE_OPENAI = bool(os.getenv("OPENAI_API_KEY"))

# Prompt template pieces
SYSTEM_PROMPT = (
    "You are an assistant that answers questions for competitive exam aspirants. "
    "Use ONLY the provided source passages (cite url and source) and do not hallucinate. "
    "If the answer is not in the sources, say 'I don't know based on the provided sources.'"
)

RETRIEVAL_HEADER = "Relevant passages (with source):\n\n"
PASSAGE_TEMPLATE = "[{i}] ({source}) {published} — {snippet}\nURL: {url}\n\n"

GEN_INSTRUCTION = (
    "Answer the user query concisely with bullet points where appropriate. "
    "Start with a one-line highlight, then 3-6 important facts, and list sources used (by id)."
)

def build_prompt(query, retrieved):
    """
    retrieved: list of dicts from Retriever.retrieve()
    """
    parts = [SYSTEM_PROMPT, "\n\n", "User query: " + query, "\n\n", RETRIEVAL_HEADER]
    for i, r in enumerate(retrieved, start=1):
        snippet = (r['content'][:400].replace("\n", " ") + ("..." if len(r['content'])>400 else ""))
        parts.append(PASSAGE_TEMPLATE.format(i=i, source=r.get("source",""), published=r.get("published",""), snippet=snippet, url=r.get("url","")))
    parts.append("\n" + GEN_INSTRUCTION + "\n\n")
    parts.append("Now answer the query using only the passages above. Cite source ids like [1], [2].\n\nAnswer:\n")
    return "".join(parts)

def call_openai(prompt):
    import openai
    openai.api_key = os.getenv("OPENAI_API_KEY")
    resp = openai.ChatCompletion.create(
        model="gpt-4o-mini" if "gpt-4o-mini" in openai.Model.list() else "gpt-4o",
        messages=[{"role":"system","content": "You are a helpful assistant."},
                  {"role":"user","content":prompt}],
        max_tokens=400,
        temperature=0.0
    )
    return resp["choices"][0]["message"]["content"].strip()

def fallback_extractive_answer(retrieved, query):
    # Simple extractive fallback: one-line highlight (first sentence of top result) + bullet facts from top 3 snippets
    if not retrieved:
        return "No relevant passages found."
    lines = []
    top = retrieved[0]
    highlight = top['content'].split(".")[0].strip()
    lines.append("Highlight: " + (highlight if highlight else "—"))
    lines.append("\nFacts:")
    for i, r in enumerate(retrieved[:4], start=1):
        snippet = r['content'].replace("\n"," ")
        fact = snippet.split(".")[0].strip()
        lines.append(f"- " + (fact if fact else snippet[:120]))
    lines.append("\nSources:")
    for i, r in enumerate(retrieved, start=1):
        lines.append(f"[{i}] {r.get('source','')} — {r.get('url','')}")
    return "\n".join(lines)

def generate_answer(query, top_k=5, category=None):
    r = Retriever()
    retrieved = r.retrieve(query, top_k=top_k, category=category)
    prompt = build_prompt(query, retrieved)
    if USE_OPENAI:
        try:
            ans = call_openai(prompt)
            return ans, retrieved
        except Exception as e:
            print("OpenAI call failed, falling back to extractive. Error:", e)
    # fallback
    ans = fallback_extractive_answer(retrieved, query)
    return ans, retrieved

# Demo
if __name__ == "__main__":
    q = "Summarize recent Indian govt policies on renewable energy and any statistics mentioned"
    ans, retrieved = generate_answer(q, top_k=5, category="Environment")
    print("\n=== GENERATED ANSWER ===\n")
    print(ans)
    print("\n=== RETRIEVED SOURCES ===")
    for i, r in enumerate(retrieved, start=1):
        print(f"[{i}] {r['category']} | {r['source']} | {r['url']}")
