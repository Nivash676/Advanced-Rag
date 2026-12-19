from fastapi import APIRouter
from app.models.schemas import HealthResponse
from app.vectorstore.faiss_store import vector_store

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Health check endpoint returning system status and current vector store metrics.
    """
    docs = vector_store.get_all_documents()
    chunks = vector_store.get_all_chunks()
    return HealthResponse(
        status="healthy",
        indexed_documents=len(docs),
        total_chunks=len(chunks)
    )
