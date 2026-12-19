import logging
from fastapi import APIRouter, HTTPException
from app.models.schemas import QueryRequest, QueryResponse, SourceCitation
from app.services.query_service import query_service
from app.retrieval.hybrid_retriever import hybrid_retriever
from app.retrieval.mmr import maximal_marginal_relevance
from app.retrieval.reranker import reranker_service
from app.retrieval.context_compressor import context_compressor
from app.services.llm_service import llm_service
from app.config.settings import settings

router = APIRouter(tags=["RAG Query"])
logger = logging.getLogger(__name__)


@router.post("/query", response_model=QueryResponse)
async def query_rag(request: QueryRequest):
    """
    Execute complete Pro RAG pipeline:
    Query Rewriting -> Hybrid Retrieval (Dense+BM25) -> RRF Fusion -> MMR Diversity -> Cross-Encoder Reranking -> Context Compression -> Grounded LLM -> Answer + Citations
    """
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Query question cannot be empty.")

    try:
        # 1. Query Rewriting using conversation memory
        search_query, was_rewritten = query_service.rewrite_query(
            question=request.question,
            session_id=request.session_id,
            llm_client=llm_service
        )

        # 2. Hybrid Retrieval (Dense FAISS + Sparse BM25 + RRF Fusion)
        hybrid_candidates = hybrid_retriever.retrieve(search_query, top_k=settings.TOP_K)

        if not hybrid_candidates:
            return QueryResponse(
                answer="I could not find this information in the provided documents.",
                rewritten_query=search_query if was_rewritten else None,
                sources=[]
            )

        # 3. MMR (Maximal Marginal Relevance) for candidate diversity
        mmr_candidates = maximal_marginal_relevance(
            query=search_query,
            candidates=hybrid_candidates,
            top_k=10,
            lambda_mult=settings.MMR_LAMBDA
        )

        # 4. Cross-Encoder Re-ranking
        reranked_candidates = reranker_service.rerank(
            query=search_query,
            candidates=mmr_candidates,
            top_k=settings.RERANK_TOP_K
        )

        # 5. Context Compression & Formatting
        compressed_context, source_passages = context_compressor.compress_context(reranked_candidates)

        # 6. LLM Grounded Generation
        answer_text = llm_service.generate_grounded_answer(
            question=request.question,
            context=compressed_context,
            sources=source_passages
        )

        # Format Citations
        citations = []
        for src in source_passages:
            citations.append(SourceCitation(
                filename=src["filename"],
                file_type=src["file_type"],
                page_number=src.get("page_number"),
                chunk_id=src["chunk_id"],
                document_id=src["document_id"],
                score=round(float(src.get("score", 0.0)), 4),
                source=src["source"],
                extraction_method=src.get("extraction_method")
            ))

        # Update Conversation Memory
        if request.session_id:
            query_service.add_turn(request.session_id, request.question, answer_text)

        return QueryResponse(
            answer=answer_text,
            rewritten_query=search_query if was_rewritten else None,
            sources=citations
        )

    except Exception as e:
        logger.error(f"Error during query execution: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Query execution failed: {str(e)}")
