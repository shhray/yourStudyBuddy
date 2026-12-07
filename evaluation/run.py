
import argparse
import csv
import json
import os
from pathlib import Path
from time import perf_counter

from dotenv import load_dotenv

from src.pdf_processing import extract_pages, chunk_pages
from src.retrieval import build_index, search, expand_hits
from src.generation import answer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    load_dotenv()

    if not os.getenv("HF_TOKEN"):
        raise ValueError("HF_TOKEN is missing from .env")

    questions_path = Path(__file__).parent / "questions.json"

    with open(questions_path, encoding="utf-8") as file:
        questions = json.load(file)

    # Process the PDF and create the FAISS index
    start = perf_counter()

    pages = extract_pages(args.pdf.read_bytes())
    chunks = chunk_pages(pages)
    index = build_index(chunks)

    print(f"Pages: {len(pages)}")
    print(f"Chunks: {len(chunks)}")
    print(f"Indexing time: {perf_counter() - start:.2f}s")

    model = os.getenv("HF_MODEL") or \
        "HuggingFaceTB/SmolLM2-1.7B-Instruct"

    fields = [
        "id",
        "category",
        "question",
        "expected",
        "expected_pages",
        "retrieved_pages",
        "answer",
        "latency_seconds",
        "model",
        "status",
        "error",
        "accuracy_score",
        "citation_score",
        "notes"
    ]

    args.output.parent.mkdir(parents=True, exist_ok=True)

    with open(args.output, "x", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()

        for q in questions:

            print(f"\nQuestion {q['id']}: {q['question']}")

            start = perf_counter()

            hits = []
            response = ""
            error = ""
            status = "ok"

            try:
                hits = search(index, q["question"], k=5)
                hits = expand_hits(index, hits)

                response = answer(q["question"], hits)

                if not response or not response.strip():
                    raise RuntimeError("Empty answer")

            except Exception as exc:
                status = "error"
                error = f"{type(exc).__name__}: {exc}"
                print(f"ERROR: {error}", flush=True)

            elapsed = perf_counter() - start

            retrieved_pages = sorted({
                chunk.page for chunk, score in hits
            })

            writer.writerow({
                "id": q["id"],
                "category": q["category"],
                "question": q["question"],
                "expected": q["expected"],
                "expected_pages": json.dumps(q["pages"]),
                "retrieved_pages": json.dumps(retrieved_pages),
                "answer": response,
                "latency_seconds": round(elapsed, 4),
                "model": model,
                "status": status,
                "error": error,
                "accuracy_score": "",
                "citation_score": "",
                "notes": ""
            })

            file.flush()

            print(f"Answer: {response}")
            print(f"Status: {status}")
            print(f"Response time: {elapsed:.2f}s")

    print(f"\nEvaluation saved to {args.output}")


if __name__ == "__main__":
    main()
