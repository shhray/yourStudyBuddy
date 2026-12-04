"""Minimal Streamlit shell for YourStudyBuddy."""

import streamlit as st
from src.pdf_processing import chunk_pages, extract_pages


st.set_page_config(page_title="YourStudyBuddy", page_icon="📚")
st.title("📚 YourStudyBuddy")
st.caption("AI-powered study assistant | CSC 603/803")
st.info("Project starter: document-based AI features are coming soon.")

uploaded_file = st.file_uploader("Upload a text-based PDF", type="pdf")
question = st.text_input("Ask a question about your material")

if uploaded_file is not None:
    st.success(f"Selected: {uploaded_file.name}")
    try:
        pages = extract_pages(uploaded_file.getvalue())
        chunks = chunk_pages(pages)
        st.caption(f"{len(pages)} pages extracted")
        st.caption(f"{len(chunks)} chunks created")
    except ValueError as exc:
        st.error(str(exc))

if st.button("Ask", disabled=not (uploaded_file and question.strip())):
    st.warning("Question answering will be added in a future milestone.")

if st.button("Generate summary", disabled=uploaded_file is None):
    st.warning("Summarization will be added in a future milestone.")
