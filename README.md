# Retrieval-Augmented Generation (RAG) for Exam-Oriented Current Affairs

This project implements a **Syllabus-Aware Retrieval-Augmented Generation (RAG) system** that converts daily news into **authentic, concise, and exam-focused current affairs notes** for competitive exam aspirants (UPSC, State PSC, SSC, CDS, banking, etc.). :contentReference[oaicite:0]{index=0}  

The system combines:

- **Retriever (FAISS + sentence embeddings)** → to fetch relevant news chunks  
- **Generator (LLM or extractive summarizer)** → to create grounded, citation-backed summaries  

so that students get **fresh, verifiable, and syllabus-aligned current affairs** instead of generic or hallucinated AI answers. :contentReference[oaicite:1]{index=1}  

---

##  Background & Motivation

Traditional study methods for current affairs have serious pain points:

- Huge **information overload** – only a small fraction of daily news is exam-relevant.  
- Notes are often **manual, time-consuming, and error-prone**.  
- Standard LLMs have **static knowledge** (training cut-off) and can **hallucinate** facts. :contentReference[oaicite:2]{index=2}  

This project uses **Retrieval-Augmented Generation (RAG)** to solve these issues:

- News is ingested from trusted sources and stored as vector embeddings.  
- For any query (e.g., *“latest RBI monetary policy”*), the system retrieves relevant chunks and generates a **factual, exam-oriented summary with citations**. :contentReference[oaicite:3]{index=3}  

---

##  Key Features

- **Syllabus-aware filtering** (Polity, Economy, Environment, IR, S&T, etc.) :contentReference[oaicite:4]{index=4}  
- **News ingestion & preprocessing** (scraping, cleaning, chunking)  
- **Sentence-transformer embeddings + FAISS index** for fast semantic retrieval :contentReference[oaicite:5]{index=5}  
- **Generation modes**  
  - LLM-based, grounded in retrieved evidence  
  - Fallback extractive summarization if API is unavailable :contentReference[oaicite:6]{index=6}  
- **Streamlit UI** for interactive querying and visualization  
- Designed specifically for **competitive exam current affairs** rather than generic QA. :contentReference[oaicite:7]{index=7}  

---

## 📂 Project Structure

```text
RAG_CurrentAffairs/
├─ __pycache__/                 # Python bytecode cache (ignored in Git)
├─ articles_text/               # Cleaned articles / chunks used for indexing
├─ data/                        # Structured data & metadata (JSON, etc.)
├─ venv/                        # Local virtual environment (ignored in Git)
├─ .env                         # API keys & configuration (ignored in Git)
├─ .gitignore                   # Git ignore rules
├─ app_streamlit.py             # Streamlit UI for querying the RAG system
├─ apply_zero_shot.py           # (Optional) zero-shot / baseline classifier
├─ build_faiss_index.py         # Embedding + FAISS index creation
├─ classify.py                  # Classical / rule-based classification helpers
├─ classify_by_embedding.py     # Syllabus-aware classification using embeddings
├─ Data_collect_and_preprocess.py  # News scraping, cleaning & chunking pipeline
├─ rag_generate.py              # Core RAG generation logic (LLM + fallback)
├─ retriever_faiss.py           # FAISS-based retriever with metadata filtering
├─ requirements.txt             # Python dependencies
└─ README.md                    # Project documentation
