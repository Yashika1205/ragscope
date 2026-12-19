from src.evaluate import answer_relevance, is_relevant, retrieval_metrics 
 
 
def test_is_relevant_is_case_insensitive(): 
    assert is_relevant("ChromaDB stores vectors", ["chromadb"]) 
    assert not is_relevant("nothing here", ["chromadb"]) 
 
 
def test_retrieval_metrics_hit_on_second_chunk(): 
    ctx = [{"text": "irrelevant"}, {"text": "the answer is 384"}, {"text": "other"}] 
    m = retrieval_metrics(ctx, ["384"]) 
    assert m["hit_rate"] == 1.0 
    assert m["mrr"] == 0.5 
    assert abs(m["context_precision"] - 1 / 3) < 1e-9 
 
 
def test_retrieval_metrics_no_hit(): 
    m = retrieval_metrics([{"text": "a"}, {"text": "b"}], ["zzz"]) 
    assert m == {"hit_rate": 0.0, "mrr": 0.0, "context_precision": 0.0} 
 
 
def test_retrieval_metrics_empty_contexts(): 
    m = retrieval_metrics([], ["zzz"]) 
    assert m["hit_rate"] == 0.0 
    assert m["context_precision"] == 0.0 
 
 
def test_answer_relevance_prefers_related_answer(): 
    q = "What does RAG combine?" 
    related = answer_relevance(q, "RAG combines a retriever with a language model.") 
    unrelated = answer_relevance(q, "Bananas are yellow fruits grown in tropical places.") 
    assert related > unrelated 
