# retriever_faiss.py 
#############          5

"""
Simple FAISS retriever with category filtering.
Requires: sentence-transformers, faiss-cpu, numpy
Usage:
    from retriever_faiss import Retriever
    r = Retriever(index_path="data/faiss_index.bin", meta_path="data/embeddings_meta.json")
    results = r.retrieve("what is the recent policy on renewable energy in India", top_k=5, category="Environment")
"""
import json
from pathlib import Path
from sentence_transformers import SentenceTransformer, util
import numpy as np
import faiss

class Retriever:
    def __init__(self, index_path="data/faiss_index.bin", meta_path="data/embeddings_meta.json",
                 model_name="all-MiniLM-L6-v2"):
        self.index_path = Path(index_path)
        self.meta_path = Path(meta_path)
        if not self.index_path.exists() or not self.meta_path.exists():
            raise FileNotFoundError("Index or metadata missing. Run build_faiss_index.py first.")
        # load index
        self.index = faiss.read_index(str(self.index_path))
        # load metadata (list ordered by embedding id)
        with open(self.meta_path, "r", encoding="utf8") as f:
            self.meta = json.load(f)
        # embedding model
        self.model = SentenceTransformer(model_name)

    def embed_query(self, text):
        emb = self.model.encode([text], convert_to_numpy=True, normalize_embeddings=True)
        return emb.astype("float32")

    def retrieve(self, query, top_k=5, category=None, score_threshold=0.0):
        """
        Returns list of dicts: {id, title, url, chunk_id, category, category_score, score, content}
        - category: if provided, filter results to that category (case-sensitive exact match)
        - score_threshold: min similarity score (cosine, since vectors normalized)
        """
        q_emb = self.embed_query(query)
        D, I = self.index.search(q_emb, min(top_k * 5, self.index.ntotal))  # overfetch then filter
        ids = I[0].tolist()
        scores = D[0].tolist()
        results = []
        # load original chunk texts lazily from chunk file to include content
        chunks = None
        chunk_file = Path("data/chunked_with_category_local.json")
        if chunk_file.exists():
            chunks = json.loads(chunk_file.read_text(encoding="utf8"))
        for idx, score in zip(ids, scores):
            if idx < 0 or idx >= len(self.meta):
                continue
            meta = self.meta[idx]
            if category and meta.get("category") != category:
                continue
            if score < score_threshold:
                continue
            item = {
                "id": idx,
                "title": meta.get("title"),
                "url": meta.get("url"),
                "published": meta.get("published"),
                "source": meta.get("source"),
                "chunk_id": meta.get("chunk_id"),
                "category": meta.get("category"),
                "category_score": meta.get("category_score"),
                "score": float(score),
                "content": (chunks[idx]["content"] if chunks is not None and idx < len(chunks) else None)
            }
            results.append(item)
            if len(results) >= top_k:
                break
        return results

# Quick interactive demo
if __name__ == "__main__":
    print("Loading retriever...")
    r = Retriever()
    queries = [
        ("latest budget measures affecting inflation", "Economy"),
        ("recent pollution and air quality updates", "Environment"),
        ("space mission or ISRO launch", "Science & Tech"),
    ]
    for q, cat in queries:
        print(f"\nQuery: {q}  (filter={cat})")
        res = r.retrieve(q, top_k=4, category=cat)
        for i, ritem in enumerate(res):
            print(f" [{i+1}] {ritem['category']} ({ritem['score']:.3f}) | {ritem['content'][:180].replace(chr(10),' ')}...")
