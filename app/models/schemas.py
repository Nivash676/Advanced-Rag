from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = "healthy"
    indexed_documents: int = 0
    total_chunks: int = 0


class UploadResponse(BaseModel):
    document_id: str
    filename: str
    file_type: str
    num_pages: Optional[int] = None
    extracted_text_length: int
    num_chunks: int
    ingestion_status: str = "success"
    message: str = "Document processed and indexed successfully."


class SourceCitation(BaseModel):
    filename: str
    file_type: str
    page_number: Optional[int] = None
    chunk_id: str
    document_id: str
    score: float
    source: str
    extraction_method: Optional[str] = None


class QueryRequest(BaseModel):
    question: str = Field(..., description="The user's query or prompt")
    session_id: Optional[str] = Field(None, description="Optional conversation session ID for contextual rewriting")


class QueryResponse(BaseModel):
    answer: str
    rewritten_query: Optional[str] = None
    sources: List[SourceCitation]


class DocumentChunkDetail(BaseModel):
    chunk_id: str
    document_id: str
    filename: str
    file_type: str
    page_number: Optional[int] = None
    source: str
    extraction_method: Optional[str] = None
    text: str


class DocumentInfo(BaseModel):
    document_id: str
    filename: str
    file_type: str
    num_chunks: int
    num_pages: Optional[int] = None
    created_at: Optional[str] = None


class DocumentListResponse(BaseModel):
    total_documents: int
    documents: List[DocumentInfo]


class DeleteDocumentResponse(BaseModel):
    document_id: str
    message: str
    status: str = "deleted"


class RetrievalCandidate(BaseModel):
    chunk_id: str
    document_id: str
    filename: str
    file_type: str
    page_number: Optional[int] = None
    text: str
    score_dense: Optional[float] = None
    score_bm25: Optional[float] = None
    score_rrf: Optional[float] = None
    score_mmr: Optional[float] = None
    score_rerank: Optional[float] = None


class SearchDebugRequest(BaseModel):
    question: str
    top_k: Optional[int] = 20
    rerank_top_k: Optional[int] = 5
    mmr_lambda: Optional[float] = 0.7


class SearchDebugResponse(BaseModel):
    query: str
    rewritten_query: Optional[str] = None
    dense_candidates: List[RetrievalCandidate]
    bm25_candidates: List[RetrievalCandidate]
    rrf_fused_candidates: List[RetrievalCandidate]
    mmr_selected_candidates: List[RetrievalCandidate]
    reranked_final_candidates: List[RetrievalCandidate]
