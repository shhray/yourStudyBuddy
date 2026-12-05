# YourStudyBuddy

An AI-powered study assistant for CSC 603/803 Generative AI at San Francisco State University.

## Stack

- Python + Streamlit (web interface)
- PyMuPDF (PDF text extraction)
- FAISS (document retrieval)
- Hugging Face Inference API (language model)

## Quick start

1. Create a virtual environment with Python 3.10 or newer (tested on Python 3.12):

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Copy the environment template and set the Hugging Face values:

   ```bash
   cp .env.example .env
   ```

   Set `HF_TOKEN` to a Hugging Face token with Inference Providers access and available credits, and set `HF_MODEL` if you want to use a model other than `meta-llama/Llama-3.1-8B-Instruct`.

4. Run the tests:

   ```bash
   pytest -q
   ```

5. Start the application:

   ```bash
   streamlit run app.py
   ```

Never commit `.env` or real credentials.

On the first run, the application downloads the `sentence-transformers/all-MiniLM-L6-v2` embedding model, which is about 90 MB.

## How it works

- PDF text is extracted from text-based PDFs in memory and split into page-associated chunks.
- Sentence embeddings represent the chunks, and FAISS retrieves passages relevant to a question.
- Neighboring chunks are included to preserve context across chunk boundaries.
- Answers are generated from retrieved context and include page citations when supported by the document.
- The summarizer produces a concise document study summary from a spread of the document's chunks.

## Security

- The Hugging Face token lives only in `.env` and is not logged or included in source code.
- PDF uploads are processed in memory; embeddings and the FAISS index are not written to disk.
- Retrieved passages and the user's question are sent to the Hugging Face Inference API to generate answers.
- Keep `.env` out of version control and use placeholder values in `.env.example`.

## Project structure

```text
app.py                  # Streamlit interface
src/pdf_processing.py   # Text extraction and splitting
src/retrieval.py        # Embedding and FAISS search pipeline
src/generation.py       # Answer and summary generation
tests/                  # Unit tests
```

## Team

- Michael Arteaga
- Shreya Rameshwar
- Aniket Soni

## Scope

This app supports text-based PDFs only; scanned pages are not supported. PDF uploads are limited to 20 MB. The 15-question evaluation is still in progress.

