import streamlit as st
from rag_generate import generate_answer  # your RAG retrieval + generation function

st.set_page_config(page_title="RAG Current Affairs Chatbot", layout="wide")
st.title("📚 Current Affairs RAG Chatbot")

if "history" not in st.session_state:
    st.session_state.history = []

st.sidebar.header("Options")
top_k = st.sidebar.slider("Number of retrieved chunks", min_value=1, max_value=10, value=5)
category = st.sidebar.selectbox("Category filter", ["All", "Polity", "Economy", "Environment", "Science & Tech"])

query = st.text_input("Ask a question about current affairs:")

ask = st.button("Submit")

if ask and query:
    cat = None if category == "All" else category
    answer, retrieved = generate_answer(query, top_k=top_k, category=cat)
    st.session_state.history.append((query, answer, retrieved))

st.subheader("💬 Conversation History")
for q, a, r in reversed(st.session_state.history):
    st.markdown(f"**Q:** {q}")
    st.markdown(f"**A:** {a}")
    st.markdown("**Sources:**")
    for idx, src in enumerate(r, 1):
        st.markdown(f"[{idx}] {src['category']} | {src['source']} | {src['url']}")
    st.markdown("---")
