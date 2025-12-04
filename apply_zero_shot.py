# apply_zero_shot.py
########### in case of locally running model

import json
from transformers import pipeline
from collections import Counter
from pathlib import Path
from tqdm import tqdm

DATA_PATH = Path("data/chunked_articles.json")
OUT_PATH = Path("data/chunked_with_category.json")

LABELS = ["Polity", "Economy", "Environment", "Science & Tech"]
MODEL = "facebook/bart-large-mnli"  # reliable zero-shot NLI model

def chunked_zero_shot(classifier, items, batch_size=16):
    results = []
    texts = [it["content"] for it in items]
    # simple batching
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        outs = classifier(batch, LABELS)  # pipeline supports batched input
        # when batched, outs is list of dicts with labels & scores
        for j, out in enumerate(outs):
            results.append((i + j, out))
    return results

def main():
    print("Loading chunks...")
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    print(f"Total chunks: {len(chunks)}")
    print("Loading classifier (this may take a moment)...")
    classifier = pipeline("zero-shot-classification", model=MODEL, device=-1)  # CPU

    print("Classifying chunks (batched)...")
    zs = chunked_zero_shot(classifier, chunks, batch_size=8)

    # attach top label and score
    for idx, out in zs:
        top_label = out["labels"][0]
        top_score = float(out["scores"][0])
        chunks[idx]["category"] = top_label
        chunks[idx]["category_score"] = top_score

    # save
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    counts = Counter(c["category"] for c in chunks)
    print("Category counts:", counts)
    # show a few examples
    print("\nSample tagged chunks:")
    shown = 0
    for c in chunks:
        if shown >= 6: break
        print(f"- {c['category']} ({c['category_score']:.3f}) | {c['content'][:140]}...")
        shown += 1

if __name__ == "__main__":
    main()
