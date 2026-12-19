import logging
from types import SimpleNamespace

import pytest

from src import generator
from src.loader import load_directory
from src.pipeline import RAGPipeline


def test_missing_directory_returns_empty(tmp_path):
    assert load_directory(tmp_path / "nope") == []


def test_bad_pdf_is_skipped(tmp_path, caplog):
    (tmp_path / "broken.pdf").write_bytes(b"not a real pdf")
    (tmp_path / "ok.txt").write_text("hello world")
    with caplog.at_level(logging.WARNING):
        docs = load_directory(tmp_path)
    assert [d["source"] for d in docs] == ["ok.txt"]
    assert "broken.pdf" in caplog.text


def test_empty_text_file_is_skipped(tmp_path):
    (tmp_path / "empty.txt").write_text("   ")
    assert load_directory(tmp_path) == []


def test_index_without_documents_raises():
    with pytest.raises(ValueError):
        RAGPipeline().index([])


def test_generator_falls_back_when_llm_fails(monkeypatch):
    monkeypatch.setattr(generator, "settings", SimpleNamespace(llm_api_key="x", llm_model="m"))

    def boom(*args, **kwargs):
        raise RuntimeError("api down")

    monkeypatch.setattr("openai.OpenAI", boom)
    ctx = [{"source": "a.txt", "text": "top chunk"}]
    assert generator.generate("q?", ctx) == "top chunk"