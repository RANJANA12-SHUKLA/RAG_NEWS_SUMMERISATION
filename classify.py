import json
import re

# ---------- 1. Load chunked articles ----------
with open("chunked_articles.json", "r", encoding="utf-8") as f:
    chunked_articles = json.load(f)

# ---------- 2. Keyword dictionary ----------
CATEGORY_KEYWORDS = {
    "Economy": [
        "gdp", "inflation", "budget", "trade", "exports", "imports", "stock market",
        "economic growth", "fiscal", "monetary policy", "tax", "bank", "finance", "investment"
    ],
    "Polity": [
        "parliament", "constitution", "supreme court", "bill", "law", "governor", "president",
        "election", "mp", "mla", "cabinet", "ministry", "policy", "democracy"
    ],
    "Environment": [
        "climate change", "pollution", "wildlife", "biodiversity", "forest", "conservation",
        "carbon emissions", "renewable", "deforestation", "ocean", "recycling", "flood", "drought"
    ],
    "Science & Tech": [
        "isro", "satellite", "artificial intelligence", "ai", "machine learning", "robotics",
        "space", "quantum", "nanotechnology", "internet", "cybersecurity", "software", "research"
    ]
}

# ---------- 3. Classification function ----------
def classify_text(text):
    text_lower = text.lower()
    scores = {category: 0 for category in CATEGORY_KEYWORDS}

    for category, keywords in CATEGORY_KEYWORDS.items():
        for kw in keywords:
            if re.search(r"\b" + re.escape(kw) + r"\b", text_lower):
                scores[category] += 1

    # Return category with highest score, or "Uncategorized"
    best_category = max(scores, key=scores.get)
    return best_category if scores[best_category] > 0 else "Uncategorized"

# ---------- 4. Classify all chunks ----------
for chunk in chunked_articles:
    chunk["category"] = classify_text(chunk["content"])

# ---------- 5. Save results ----------
with open("classified_articles.json", "w", encoding="utf-8") as f:
    json.dump(chunked_articles, f, ensure_ascii=False, indent=2)

print("✅ Classified articles saved to classified_articles.json")

# ---------- 6. Preview sample ----------
for art in chunked_articles[:5]:
    print(f"[{art['category']}] {art['title']} (Chunk {art['chunk_id']})")
