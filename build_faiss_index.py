# build_faiss_index.py
"""
Build FAISS index from classified chunks.
Input: data/chunked_with_category_local.json
Output:
 - data/faiss_index.bin  (FAISS index)
 - data/embeddings_meta.json (metadata list with id, title, url, published, source, chunk_id, category, score)
 - data/embeddings.npy (optional: raw numpy array)
Run: python build_faiss_index.py
"""
import json, os
from pathlib import Path
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss
from tqdm import tqdm

# ---------- CONFIG ----------
IN_PATH = Path("data/chunked_with_category_local.json")  # output of classify_by_embedding.py
INDEX_PATH = Path("data/faiss_index.bin")
META_PATH = Path("data/embeddings_meta.json")
EMB_NPY = Path("data/embeddings.npy")
MODEL_NAME = "all-MiniLM-L6-v2"
BATCH_SIZE = 128  # safe for CPU; reduce if memory issues

# ---------- LOAD ----------
if not IN_PATH.exists():
    raise FileNotFoundError(f"{IN_PATH} not found. Run classification first.")
chunks = json.loads(IN_PATH.read_text(encoding="utf8"))
print(f"Loaded {len(chunks)} chunks")

# ---------- MODEL ----------
model = SentenceTransformer(MODEL_NAME)
dim = model.get_sentence_embedding_dimension()
print("Embedding dim:", dim)

# ---------- ENCODE IN BATCHES ----------
embs_list = []
meta = []
for i in tqdm(range(0, len(chunks), BATCH_SIZE), desc="Embedding batches"):
    batch = chunks[i:i+BATCH_SIZE]
    texts = [c["content"] for c in batch]
    embs = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
    embs_list.append(embs)
    for j, c in enumerate(batch):
        idx = i + j
        meta.append({
            "id": idx,
            "title": c.get("title"),
            "url": c.get("url"),
            "published": c.get("published"),
            "source": c.get("source"),
            "chunk_id": c.get("chunk_id"),
            "category": c.get("category"),
            "category_score": c.get("category_score")
        })

# stack and save raw embeddings (optional)
embeddings = np.vstack(embs_list).astype("float32")
np.save(EMB_NPY, embeddings)
print("Saved raw embeddings ->", EMB_NPY)

# ---------- BUILD FAISS INDEX ----------
index = faiss.IndexFlatIP(dim)  # Inner product on normalized vectors = cosine similarity
index.add(embeddings)
faiss.write_index(index, str(INDEX_PATH))
print("FAISS index saved ->", INDEX_PATH)

# ---------- SAVE META ----------
with open(META_PATH, "w", encoding="utf8") as f:
    json.dump(meta, f, ensure_ascii=False, indent=2)
print("Metadata saved ->", META_PATH)

# ---------- QUICK TEST (sanity) ----------
# pick first embedding and query top-3
D, I = index.search(embeddings[:1], 3)
print("Sanity test: nearest ids for item 0:", I[0].tolist(), "scores:", D[0].tolist())
