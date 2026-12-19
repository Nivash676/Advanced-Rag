import logging
from typing import List, Tuple, Dict, Any
from app.retrieval.dense_retriever import dense_retriever
from app.retrieval.bm25_retriever import bm25_retriever
from app.config.settings import settings

logger = logging.getLogger(__name__)


def reciprocal_rank_fusion(
    dense_results: List[Tuple[Dict[str, Any], float]],
    bm25_results: List[Tuple[Dict[str, Any], float]],
    rrf_k: int = 60
) -> List[Dict[str, Any]]:
    """
    Reciprocal Rank Fusion (RRF) algorithm to combine Dense Vector search and Sparse BM25 search.
    RRF Score = 1 / (rrf_k + rank_dense) + 1 / (rrf_k + rank_bm25)
    """
    fused_candidates: Dict[str, Dict[str, Any]] = {}

    # Process Dense ranks
    for rank, (chunk, score) in enumerate(dense_results):
        cid = chunk["chunk_id"]
        if cid not in fused_candidates:
            fused_candidates[cid] = {
                "chunk": dict(chunk),
                "score_dense": float(score),
                "score_bm25": 0.0,
                "rrf_score": 0.0
            }
        fused_candidates[cid]["score_dense"] = float(score)
        fused_candidates[cid]["rrf_score"] += 1.0 / (rrf_k + rank + 1)

    # Process BM25 ranks
    for rank, (chunk, score) in enumerate(bm25_results):
        cid = chunk["chunk_id"]
        if cid not in fused_candidates:
            fused_candidates[cid] = {
                "chunk": dict(chunk),
                "score_dense": 0.0,
                "score_bm25": float(score),
                "rrf_score": 0.0
            }
        fused_candidates[cid]["score_bm25"] = float(score)
        fused_candidates[cid]["rrf_score"] += 1.0 / (rrf_k + rank + 1)

    # Sort candidates by combined RRF score descending
    sorted_candidates = sorted(
        fused_candidates.values(),
        key=lambda x: x["rrf_score"],
        reverse=True
    )

    logger.info(f"RRF fusion combined {len(dense_results)} dense and {len(bm25_results)} BM25 results into {len(sorted_candidates)} unique candidates.")
    return sorted_candidates


class HybridRetriever:
    def retrieve(self, query: str, top_k: int = settings.TOP_K) -> List[Dict[str, Any]]:
        """
        Execute Hybrid Retrieval:
        1. Dense Vector Search (top_k)
        2. Sparse BM25 Search (top_k)
        3. Reciprocal Rank Fusion (RRF)
        Returns candidate dict list sorted by RRF score.
        """
        dense_results = dense_retriever.retrieve(query, top_k=top_k)
        bm25_results = bm25_retriever.retrieve(query, top_k=top_k)

        fused_results = reciprocal_rank_fusion(dense_results, bm25_results)
        return fused_results[:top_k]


hybrid_retriever = HybridRetriever()
