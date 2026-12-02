from knowledge_assistant.citations import validate_citations

def test_valid_citation():
    chunks = [{"source":"policy.pdf","page":2,"text":"hello"}]
    answer = "Fact. [Source: policy.pdf, Page 2]"
    assert validate_citations(answer, chunks)["valid"]

def test_invalid_citation():
    chunks = [{"source":"policy.pdf","page":2,"text":"hello"}]
    answer = "Fact. [Source: other.pdf, Page 9]"
    assert validate_citations(answer, chunks)["invalid"]
