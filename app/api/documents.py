import logging
from fastapi import APIRouter, HTTPException
from app.models.schemas import DocumentListResponse, DocumentInfo, DeleteDocumentResponse
from app.vectorstore.faiss_store import vector_store

router = APIRouter(tags=["Document Management"])
logger = logging.getLogger(__name__)


@router.get("/documents", response_model=DocumentListResponse)
async def list_documents():
    """
    List all currently indexed documents and their summary metadata.
    """
    docs_summary = vector_store.get_all_documents()
    document_infos = [
        DocumentInfo(
            document_id=d["document_id"],
            filename=d["filename"],
            file_type=d["file_type"],
            num_chunks=d["num_chunks"],
            num_pages=d.get("num_pages")
        )
        for d in docs_summary
    ]

    return DocumentListResponse(
        total_documents=len(document_infos),
        documents=document_infos
    )


@router.delete("/documents/{document_id}", response_model=DeleteDocumentResponse)
async def delete_document(document_id: str):
    """
    Delete a document from the vector store and rebuild the index excluding its chunks.
    """
    success = vector_store.delete_document(document_id)
    if not success:
        raise HTTPException(
            status_code=404,
            detail=f"Document ID '{document_id}' not found in vector store."
        )

    return DeleteDocumentResponse(
        document_id=document_id,
        message=f"Document '{document_id}' successfully removed from knowledge base.",
        status="deleted"
    )
