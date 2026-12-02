from knowledge_assistant.context_manager import fit_context

def test_context_budget():
    chunks = [{"source":"a.txt","page":1,"text":"one two three"}]
    assert len(fit_context(chunks, budget=100)) == 1
    assert len(fit_context(chunks, budget=1)) == 0
