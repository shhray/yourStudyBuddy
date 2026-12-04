import os
from unittest.mock import patch

import pytest

from src.generation import answer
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
