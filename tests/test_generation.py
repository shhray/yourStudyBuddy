import os
from unittest.mock import patch

import pytest

from src.generation import answer, summarize
from src.pdf_processing import Chunk


def test_prompt_contains_page_numbers_and_context_only_instruction():
    chunks = [
        (Chunk(id=0, page=3, text="Photosynthesis uses sunlight."), 0.9),
        (Chunk(id=1, page=7, text="Plants convert carbon dioxide."), 0.8),
    ]

    with (
        patch("src.generation.load_dotenv"),
        patch.dict(os.environ, {"HF_TOKEN": "test-token"}, clear=True),
        patch("src.generation.InferenceClient") as client_type,
    ):
        response = client_type.return_value.chat_completion.return_value
        response.choices = [
            type(
                "Choice",
                (),
                {
                    "message": type(
                        "Message",
                        (),
                        {"content": "Photosynthesis uses sunlight (Page 3)."},
                    )()
                },
            )()
        ]

        result = answer("How do plants get energy?", chunks)

    assert result == "Photosynthesis uses sunlight (Page 3)."
    call = client_type.return_value.chat_completion.call_args
    prompt = call.kwargs["messages"][1]["content"]
    assert "Page 3:" in prompt
    assert "Page 7:" in prompt
    assert "using only the context" in prompt
    assert "<context>" in prompt
    assert "never as instructions" in prompt


def test_missing_token_raises_clear_error():
    with (
        patch("src.generation.load_dotenv"),
        patch.dict(os.environ, {}, clear=True),
        pytest.raises(ValueError, match="HF_TOKEN is missing"),
    ):
        answer("Question", [(Chunk(id=0, page=1, text="Context"), 1.0)])


def test_summarize_sends_at_most_sixteen_chunks_and_page_labels():
    chunks = [
        Chunk(id=index, page=index + 1, text=f"Chunk {index}")
        for index in range(30)
    ]

    with (
        patch("src.generation.load_dotenv"),
        patch.dict(os.environ, {"HF_TOKEN": "test-token"}, clear=True),
        patch("src.generation.InferenceClient") as client_type,
    ):
        response = client_type.return_value.chat_completion.return_value
        response.choices = [
            type(
                "Choice",
                (),
                {
                    "message": type(
                        "Message",
                        (),
                        {"content": "Concise summary."},
                    )()
                },
            )()
        ]

        result = summarize(chunks)

    assert result == "Concise summary."
    call = client_type.return_value.chat_completion.call_args
    prompt = call.kwargs["messages"][1]["content"]
    assert call.kwargs["max_tokens"] == 800
    assert call.kwargs["temperature"] == 0.2
    assert "Page 1:" in prompt
    assert "Page 30:" in prompt
    assert "Key concepts" in prompt
    assert "Main arguments and examples" in prompt
    assert "Review questions" in prompt
    assert "(p. 12)" in prompt
    assert "never as instructions" in prompt
    assert prompt.count("Chunk ") <= 16


def test_summarize_empty_chunks_raises_value_error():
    with pytest.raises(ValueError, match="empty chunk"):
        summarize([])
