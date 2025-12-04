# classify_by_embedding.py
"""
Fast local zero-shot via embeddings.
Writes: data/chunked_with_category_local.json
"""
import json, math
from pathlib import Path
from sentence_transformers import SentenceTransformer, util
from collections import Counter
from tqdm import tqdm

DATA_IN = Path("data/chunked_articles.json")
DATA_OUT = Path("data/chunked_with_category_local.json")
MODEL_NAME = "all-MiniLM-L6-v2"   # small & fast

LABELS = {
    "Polity": "politics government parliament elections policy judiciary foreign affairs governance",
    "Economy": "economy finance markets gdp inflation budget trade banking industry fiscal monetary policy",
    "Environment": "environment climate biodiversity pollution conservation disaster renewable energy",
    "Science & Tech": "science technology research space ai biotech startups semiconductors innovation"
}

BATCH_SIZE = 64  # larger batch for embeddings (adjust to memory)

def load_chunks(p):
    return json.loads(p.read_text(encoding="utf8"))

def save_chunks(p, chunks):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf8")

def main():
    print("Loading model:", MODEL_NAME)
    model = SentenceTransformer(MODEL_NAME)
    label_texts = list(LABELS.values())
    label_names = list(LABELS.keys())
    label_embs = model.encode(label_texts, convert_to_tensor=True, normalize_embeddings=True)

    chunks = load_chunks(DATA_IN)
    n = len(chunks)
    print(f"Total chunks: {n}")

    # process in batches to avoid memory spikes
    for i in tqdm(range(0, n, BATCH_SIZE), desc="Batches"):
        batch = [chunks[j]["content"] for j in range(i, min(i+BATCH_SIZE, n))]
        emb = model.encode(batch, convert_to_tensor=True, normalize_embeddings=True)
        # cosine similarity between batch emb and label_embs -> shape (batch, labels)
        sims = util.cos_sim(emb, label_embs)  # torch tensor
        # for each item, pick best label
        for k in range(sims.shape[0]):
            row = sims[k]
            best_idx = int(row.argmax())
            best_score = float(row[best_idx])
            idx = i + k
            chunks[idx]["category"] = label_names[best_idx]
            chunks[idx]["category_score"] = best_score

    save_chunks(DATA_OUT, chunks)
    counts = Counter(c.get("category","Uncategorized") for c in chunks)
    print("Saved:", DATA_OUT)
    print("Category counts:", dict(counts))
    # show a few samples
    for c in chunks[:5]:
        print(f"- {c['category']} ({c['category_score']:.3f}) | {c['content'][:100].replace(chr(10),' ')}...")

if __name__ == "__main__":
    main()
# classify_by_embedding.py
"""
Fast local zero-shot via embeddings.
Writes: data/chunked_with_category_local.json
"""
import json, math
from pathlib import Path
from sentence_transformers import SentenceTransformer, util
from collections import Counter
from tqdm import tqdm

DATA_IN = Path("data/chunked_articles.json")
DATA_OUT = Path("data/chunked_with_category_local.json")
MODEL_NAME = "all-MiniLM-L6-v2"   # small & fast

LABELS = {
    "Polity": "politics government parliament elections policy judiciary foreign affairs governance",
    "Economy": "economy finance markets gdp inflation budget trade banking industry fiscal monetary policy",
    "Environment": "environment climate biodiversity pollution conservation disaster renewable energy",
    "Science & Tech": "science technology research space ai biotech startups semiconductors innovation"
}

BATCH_SIZE = 64  # larger batch for embeddings (adjust to memory)

def load_chunks(p):
    return json.loads(p.read_text(encoding="utf8"))

def save_chunks(p, chunks):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf8")

def main():
    print("Loading model:", MODEL_NAME)
    model = SentenceTransformer(MODEL_NAME)
    label_texts = list(LABELS.values())
    label_names = list(LABELS.keys())
    label_embs = model.encode(label_texts, convert_to_tensor=True, normalize_embeddings=True)

    chunks = load_chunks(DATA_IN)
    n = len(chunks)
    print(f"Total chunks: {n}")

    # process in batches to avoid memory spikes
    for i in tqdm(range(0, n, BATCH_SIZE), desc="Batches"):
        batch = [chunks[j]["content"] for j in range(i, min(i+BATCH_SIZE, n))]
        emb = model.encode(batch, convert_to_tensor=True, normalize_embeddings=True)
        # cosine similarity between batch emb and label_embs -> shape (batch, labels)
        sims = util.cos_sim(emb, label_embs)  # torch tensor
        # for each item, pick best label
        for k in range(sims.shape[0]):
            row = sims[k]
            best_idx = int(row.argmax())
            best_score = float(row[best_idx])
            idx = i + k
            chunks[idx]["category"] = label_names[best_idx]
            chunks[idx]["category_score"] = best_score

    save_chunks(DATA_OUT, chunks)
    counts = Counter(c.get("category","Uncategorized") for c in chunks)
    print("Saved:", DATA_OUT)
    print("Category counts:", dict(counts))
    # show a few samples
    for c in chunks[:5]:
        print(f"- {c['category']} ({c['category_score']:.3f}) | {c['content'][:100].replace(chr(10),' ')}...")

if __name__ == "__main__":
    main()
