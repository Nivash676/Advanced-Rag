import pytest
from app.retrieval.mmr import maximal_marginal_relevance
from app.retrieval.context_compressor import context_compressor


def test_mmr_selection():
    candidates = [
        {"chunk": {"chunk_id": "c1", "text": "ABC Technologies headquarters in Chennai."}, "rrf_score": 0.9},
        {"chunk": {"chunk_id": "c2", "text": "ABC Technologies headquarters located in Chennai India."}, "rrf_score": 0.88},
        {"chunk": {"chunk_id": "c3", "text": "The company was established in 2015."}, "rrf_score": 0.75}
    ]

    selected = maximal_marginal_relevance("Where is ABC Technologies headquartered?", candidates, top_k=2, lambda_mult=0.5)
    assert len(selected) == 2
    assert "score_mmr" in selected[0]


def test_context_compression():
    candidates = [
        {
            "chunk": {
                "chunk_id": "c1",
                "document_id": "d1",
                "filename": "doc1.txt",
                "file_type": "txt",
                "page_number": 1,
                "text": "ABC Technologies headquarters in Chennai."
            },
            "score_rerank": 2.5
        }
    ]

    compressed_str, sources = context_compressor.compress_context(candidates)
    assert "ABC Technologies" in compressed_str
    assert len(sources) == 1
    assert sources[0]["filename"] == "doc1.txt"
