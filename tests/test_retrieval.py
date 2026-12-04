from unittest.mock import patch

import numpy as np
import pytest

from src.pdf_processing import Chunk
from src.retrieval import build_index, search


class FakeEmbeddingModel:
    """Small deterministic embedding model for retrieval tests."""

    vocabulary = ("photosynthesis", "light", "planet", "space")

    def encode(self, texts, batch_size=64, normalize_embeddings=True):
        vectors = []
        for text in texts:
            lowered = text.lower()
            vector = np.array(
                [float(word in lowered) for word in self.vocabulary],
                dtype=np.float32,
            )
            norm = np.linalg.norm(vector)
            vectors.append(vector / norm if normalize_embeddings and norm else vector)
        return np.asarray(vectors, dtype=np.float32)


@pytest.fixture(autouse=True)
def fake_embedding_model():
    with patch("src.retrieval._get_embedding_model", return_value=FakeEmbeddingModel()):
        yield


def test_related_query_returns_right_top_result():
    chunks = [
        Chunk(id=0, page=1, text="Planet and space"),
        Chunk(id=1, page=2, text="Photosynthesis uses light"),
    ]

    index = build_index(chunks)
    hits = search(index, "How does photosynthesis use light?", k=2)

    assert hits[0][0].id == 1


def test_k_larger_than_index_size_returns_all_chunks():
    chunks = [
        Chunk(id=0, page=1, text="Photosynthesis"),
        Chunk(id=1, page=1, text="Planet"),
    ]

    index = build_index(chunks)

    assert len(search(index, "photosynthesis", k=10)) == 2


def test_empty_chunk_list_raises_value_error():
    with pytest.raises(ValueError):
        build_index([])
