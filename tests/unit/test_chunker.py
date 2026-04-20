import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent.parent))

import pytest
from app.services.chunker import DocumentChunker


SAMPLE_PAGES = [
    {
        "content": "Artificial intelligence is transforming industries. " * 50,
        "source": "test.pdf",
        "page": 1,
    },
    {
        "content": "Machine learning models require large datasets. " * 30,
        "source": "test.pdf",
        "page": 2,
    },
]


def test_chunker_returns_chunks():
    chunker = DocumentChunker(chunk_size=256, chunk_overlap=30)
    chunks = chunker.chunk(SAMPLE_PAGES)
    assert len(chunks) > 0


def test_chunker_chunk_ids_are_unique():
    chunker = DocumentChunker(chunk_size=256, chunk_overlap=30)
    chunks = chunker.chunk(SAMPLE_PAGES)
    ids = [c["chunk_id"] for c in chunks]
    assert len(ids) == len(set(ids))


def test_chunker_preserves_source():
    chunker = DocumentChunker(chunk_size=256, chunk_overlap=30)
    chunks = chunker.chunk(SAMPLE_PAGES)
    for chunk in chunks:
        assert chunk["source"] == "test.pdf"


def test_chunker_no_empty_chunks():
    chunker = DocumentChunker(chunk_size=256, chunk_overlap=30)
    chunks = chunker.chunk(SAMPLE_PAGES)
    for chunk in chunks:
        assert chunk["content"].strip() != ""


def test_chunker_empty_input():
    chunker = DocumentChunker()
    chunks = chunker.chunk([])
    assert chunks == []
