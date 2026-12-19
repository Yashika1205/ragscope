import pytest 
 
from src.chunker import chunk_by_sentences, chunk_text, split_sentences 
 
 
def test_fixed_chunk_sizes(): 
    chunks = chunk_text("a" * 1200, 500, 50) 
    assert [len(c) for c in chunks] == [500, 500, 300] 
 
 
def test_overlap_must_be_smaller(): 
    with pytest.raises(ValueError): 
        chunk_text("hello", 10, 10) 
 
 
def test_empty_text_gives_no_chunks(): 
    assert chunk_text("", 100, 10) == [] 
 
 
def test_split_sentences(): 
    assert split_sentences("One. Two! Three?") == ["One.", "Two!", "Three?"] 
 
 
def test_sentence_chunks_respect_limit(): 
    text = "RAG is great. It retrieves docs! Does it work? Yes it does." 
    assert chunk_by_sentences(text, 40) == ["RAG is great. It retrieves docs!", "Does it work? Yes it does."] 
