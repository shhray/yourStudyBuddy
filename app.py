"""Minimal Streamlit shell for YourStudyBuddy."""

import hashlib

import streamlit as st
from src.generation import answer, summarize
from src.pdf_processing import chunk_pages, extract_pages
from src.retrieval import build_index, expand_hits, search


st.set_page_config(page_title="YourStudyBuddy", page_icon="📚")
st.title("📚 YourStudyBuddy")
st.caption("AI-powered study assistant | CSC 603/803")
st.info("Project starter: document-based AI features are coming soon.")

file_hash = None
chunks = None

uploaded_file = st.file_uploader("Upload a text-based PDF", type="pdf")
question = st.text_input("Ask a question about your material")

if uploaded_file is not None:
    st.success(f"Selected: {uploaded_file.name}")
    try:
        file_bytes = uploaded_file.getvalue()
        file_hash = hashlib.sha256(file_bytes).hexdigest()
        pages = extract_pages(file_bytes)
        chunks = chunk_pages(pages)
        st.caption(f"{len(pages)} pages extracted")
        st.caption(f"{len(chunks)} chunks created")

        if "retrieval_indexes" not in st.session_state:
            st.session_state.retrieval_indexes = {}
        if file_hash not in st.session_state.retrieval_indexes:
            st.session_state.retrieval_indexes[file_hash] = build_index(chunks)
        index = st.session_state.retrieval_indexes[file_hash]
    except ValueError as exc:
        st.error(str(exc))
        index = None
else:
    index = None

if st.button("Ask", disabled=not (uploaded_file and question.strip())):
    if index is not None:
        try:
            hits = search(index, question, k=5)
            expanded_hits = []
            if not hits:
                st.info("No relevant chunks found.")
            else:
                expanded_hits = expand_hits(index, hits)
                try:
                    model_answer = answer(question, expanded_hits)
                    st.subheader("Answer")
                    st.write(model_answer)
                except (ValueError, RuntimeError) as exc:
                    st.error(str(exc))
            for chunk, score in expanded_hits:
                with st.expander(f"Page {chunk.page} | Score: {score:.4f}"):
                    st.write(chunk.text)
        except ValueError as exc:
            st.error(str(exc))

if st.button("Generate summary", disabled=uploaded_file is None or chunks is None):
    if file_hash is not None and chunks is not None:
        if "summaries" not in st.session_state:
            st.session_state.summaries = {}
        if file_hash not in st.session_state.summaries:
            try:
                with st.spinner("Generating study summary..."):
                    st.session_state.summaries[file_hash] = summarize(chunks)
            except (ValueError, RuntimeError) as exc:
                st.error(str(exc))
        if file_hash in st.session_state.summaries:
            st.subheader("Summary")
            st.write(st.session_state.summaries[file_hash])
