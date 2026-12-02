from knowledge_assistant.retrieval import reciprocal_rank_fusion

def test_rrf_combines_rankings():
    a = {"id":"a","text":"alpha"}
    b = {"id":"b","text":"beta"}
    result = reciprocal_rank_fusion([a,b], [b,a])
    assert len(result) == 2
    assert result[0]["id"] in {"a","b"}
