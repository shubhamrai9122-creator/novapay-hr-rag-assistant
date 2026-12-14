"""Streamlit chat UI for the NovaPay HR policy assistant.

Run:  streamlit run app.py
"""

import streamlit as st

import config
from main import QUESTIONS
from rag import answer_with_details

st.set_page_config(page_title="NovaPay HR Policy Assistant", page_icon="📘", layout="centered")
st.title("NovaPay HR Policy Assistant")
st.caption("Answers come only from the NovaPay Global HR, Compensation & Benefits Manual (50 pages). "
           "If the manual does not say, the answer is `[not found]`.")


@st.cache_resource(show_spinner="Loading models and the vector database...")
def warm_up():
    answer_with_details("warm-up")   # loads embeddings, BM25 index, re-ranker, ChromaDB once
    return True


with st.sidebar:
    st.subheader("Assessment questions")
    for i, q in enumerate(QUESTIONS, start=1):
        if st.button(f"Q{i}", help=q, use_container_width=True):
            st.session_state.pending = q
    st.divider()
    show_chunks = st.toggle("Show retrieved chunks", value=False)
    if not config.GEMINI_API_KEY:
        st.error("GEMINI_API_KEY is not set in .env")

if "history" not in st.session_state:
    st.session_state.history = []

for turn in st.session_state.history:
    with st.chat_message("user"):
        st.write(turn["q"])
    with st.chat_message("assistant"):
        st.write(turn["r"]["answer"])
        if turn["r"]["sources"]:
            st.caption("Sources: " + ", ".join(turn["r"]["sources"]))

question = st.chat_input("Ask about ESOPs, travel, leave, benefits...") or st.session_state.pop("pending", None)
if question:
    warm_up()
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching the manual..."):
            r = answer_with_details(question)
        st.write(r["answer"])
        if r["sources"]:
            st.caption("Sources: " + ", ".join(r["sources"]))
        if show_chunks:
            with st.expander(f"Retrieved chunks ({r['reason']})"):
                for c in r["chunks"]:
                    st.markdown(f"**{c['id']}** · page {c['page']} · re-rank score {c['score']:.2f}")
                    st.text(c["text"])
    st.session_state.history.append({"q": question, "r": r})
