import logging
from fastapi import APIRouter, HTTPException
from app.models.schemas import SearchDebugRequest, SearchDebugResponse, RetrievalCandidate
from app.retrieval.dense_retriever import dense_retriever
from app.retrieval.bm25_retriever import bm25_retriever
from app.retrieval.hybrid_retriever import hybrid_retriever
from app.retrieval.mmr import maximal_marginal_relevance
from app.retrieval.reranker import reranker_service
from app.config.settings import settings

router = APIRouter(tags=["Retrieval Debug & Search"])
logger = logging.getLogger(__name__)


def map_candidate(chunk: dict, text: str = None, score_dense: float = None, score_bm25: float = None, score_rrf: float = None, score_mmr: float = None, score_rerank: float = None) -> RetrievalCandidate:
    """Helper to convert candidate dict to RetrievalCandidate pydantic object."""
    c = chunk.get("chunk", chunk)
    return RetrievalCandidate(
        chunk_id=c.get("chunk_id", ""),
        document_id=c.get("document_id", ""),
        filename=c.get("filename", ""),
        file_type=c.get("file_type", ""),
        page_number=c.get("page_number"),
        text=c.get("text", text or ""),
        score_dense=score_dense if score_dense is not None else chunk.get("score_dense"),
        score_bm25=score_bm25 if score_bm25 is not None else chunk.get("score_bm25"),
        score_rrf=score_rrf if score_rrf is not None else chunk.get("rrf_score"),
        score_mmr=score_mmr if score_mmr is not None else chunk.get("score_mmr"),
        score_rerank=score_rerank if score_rerank is not None else chunk.get("score_rerank")
    )


@router.post("/search", response_model=SearchDebugResponse)
async def search_debug(request: SearchDebugRequest):
    """
    Retrieval evaluation and debug endpoint.
    Executes and exposes raw scores for Dense Vector, BM25, RRF Fusion, MMR, and Cross-Encoder Reranking WITHOUT invoking the LLM.
    """
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Search question cannot be empty.")

    query = request.question
    top_k = request.top_k or settings.TOP_K

    # 1. Dense retrieval
    dense_res = dense_retriever.retrieve(query, top_k=top_k)
    dense_candidates = [
        map_candidate(chunk, score_dense=score) for chunk, score in dense_res
    ]

    # 2. BM25 retrieval
    bm25_res = bm25_retriever.retrieve(query, top_k=top_k)
    bm25_candidates = [
        map_candidate(chunk, score_bm25=score) for chunk, score in bm25_res
    ]

    # 3. Hybrid RRF retrieval
    rrf_fused = hybrid_retriever.retrieve(query, top_k=top_k)
    rrf_candidates = [map_candidate(item) for item in rrf_fused]

    # 4. MMR Selection
    mmr_res = maximal_marginal_relevance(
        query=query,
        candidates=rrf_fused,
        top_k=10,
        lambda_mult=request.mmr_lambda or settings.MMR_LAMBDA
    )
    mmr_candidates = [map_candidate(item) for item in mmr_res]

    # 5. Cross-Encoder Re-ranking
    reranked_res = reranker_service.rerank(
        query=query,
        candidates=mmr_res,
        top_k=request.rerank_top_k or settings.RERANK_TOP_K
    )
    reranked_candidates = [map_candidate(item) for item in reranked_res]

    return SearchDebugResponse(
        query=query,
        rewritten_query=None,
        dense_candidates=dense_candidates,
        bm25_candidates=bm25_candidates,
        rrf_fused_candidates=rrf_candidates,
        mmr_selected_candidates=mmr_candidates,
        reranked_final_candidates=reranked_candidates
    )
