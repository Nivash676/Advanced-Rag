import os
import logging
from fastapi import APIRouter, UploadFile, File, HTTPException
from app.models.schemas import UploadResponse
from app.utils.file_utils import validate_and_save_upload
from app.services.document_service import document_service
from app.vectorstore.faiss_store import vector_store
from app.config.settings import settings

router = APIRouter(tags=["Document Ingestion"])
logger = logging.getLogger(__name__)


@router.post("/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)):
    """
    Upload and ingest a document or image file (.pdf, .txt, .png, .jpg, .jpeg, .webp).
    Extracts text/OCR, creates chunks with metadata, generates embeddings, and updates FAISS index.
    """
    try:
        saved_path, file_ext, sanitized_name = await validate_and_save_upload(file, settings.UPLOAD_DIR)

        doc_summary, chunks = document_service.process_file(
            filepath=saved_path,
            original_filename=sanitized_name,
            file_ext=file_ext
        )

        success = vector_store.add_document(doc_summary, chunks)

        if not success:
            raise HTTPException(
                status_code=400,
                detail=f"Document '{sanitized_name}' has already been indexed or contains no readable text."
            )

        return UploadResponse(
            document_id=doc_summary["document_id"],
            filename=doc_summary["filename"],
            file_type=doc_summary["file_type"],
            num_pages=doc_summary.get("num_pages"),
            extracted_text_length=doc_summary["extracted_text_length"],
            num_chunks=doc_summary["num_chunks"],
            ingestion_status="success",
            message=f"Document '{sanitized_name}' successfully processed into {len(chunks)} chunks and indexed in FAISS."
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error during file ingestion: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to ingest document: {str(e)}")
