from unittest.mock import patch

import numpy as np
import pytest

from src.pdf_processing import Chunk
from src.retrieval import Index, build_index, expand_hits, search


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


def test_expand_hits_includes_neighbors_and_removes_duplicates():
    chunks = [
        Chunk(id=0, page=1, text="Zero"),
        Chunk(id=1, page=2, text="One"),
        Chunk(id=2, page=3, text="Two"),
        Chunk(id=3, page=4, text="Three"),
    ]
    index = Index(
        faiss_index=None,
        chunks=chunks,
    )

    expanded = expand_hits(index, [(chunks[2], 0.9), (chunks[1], 0.8)], window=1)

    assert [chunk.id for chunk, _score in expanded] == [0, 1, 2, 3]
    scores = {chunk.id: score for chunk, score in expanded}
    assert scores[1] == 0.9


def test_expand_hits_respects_chunk_cap():
    chunks = [
        Chunk(id=index, page=index + 1, text=f"Chunk {index}")
        for index in range(6)
    ]
    index = Index(faiss_index=None, chunks=chunks)

    expanded = expand_hits(
        index,
        [(chunks[0], 0.5), (chunks[5], 0.9)],
        window=1,
        max_chunks=3,
    )

    assert len(expanded) == 3


def test_expand_hits_handles_first_and_last_chunk_edges():
    chunks = [
        Chunk(id=0, page=1, text="First"),
        Chunk(id=1, page=2, text="Middle"),
        Chunk(id=2, page=3, text="Last"),
    ]
    index = Index(faiss_index=None, chunks=chunks)

    first = expand_hits(index, [(chunks[0], 0.7)])
    last = expand_hits(index, [(chunks[2], 0.7)])

    assert [chunk.id for chunk, _score in first] == [0, 1]
    assert [chunk.id for chunk, _score in last] == [1, 2]
