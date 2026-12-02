import pytest
from knowledge_assistant.chunking import chunk_text, stable_chunk_id

def test_chunk_text_returns_content():
    chunks = chunk_text("one two three four five six", chunk_size=4, overlap=1)
    assert chunks and "one" in chunks[0]

def test_invalid_overlap():
    with pytest.raises(ValueError):
        chunk_text("a b c", chunk_size=3, overlap=3)

def test_stable_id():
    assert stable_chunk_id("a.txt", 1, "hello") == stable_chunk_id("a.txt", 1, "hello")
