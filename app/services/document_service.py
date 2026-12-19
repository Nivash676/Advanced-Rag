import os
import uuid
import re
import logging
from typing import List, Dict, Any, Optional
from app.config.settings import settings
from app.services.pdf_service import extract_text_from_pdf
from app.services.ocr_service import extract_text_from_image

logger = logging.getLogger(__name__)


def clean_text(text: str) -> str:
    """Normalize whitespace and remove non-printable characters."""
    if not text:
        return ""
    # Replace multiple spaces/newlines with single equivalents
    text = re.sub(r'[\r\n]+', '\n', text)
    text = re.sub(r'[ \t]+', ' ', text)
    return text.strip()


def recursive_chunk_text(
    text: str,
    chunk_size: int = settings.CHUNK_SIZE,
    chunk_overlap: int = settings.CHUNK_OVERLAP,
    separators: List[str] = None
) -> List[str]:
    """
    Intelligent document-aware recursive text splitter.
    Splits text recursively using paragraphs, sentences, and words to respect document boundary logic.
    """
    if separators is None:
        separators = ["\n\n", "\n", ". ", "; ", " ", ""]

    text = clean_text(text)
    if not text:
        return []

    if len(text) <= chunk_size:
        return [text]

    chunks = []
    # Find best separator
    chosen_sep = separators[-1]
    for sep in separators:
        if sep in text:
            chosen_sep = sep
            break

    splits = text.split(chosen_sep) if chosen_sep != "" else list(text)

    current_chunk = ""
    for s in splits:
        piece = s if chosen_sep in ["", " "] else s + chosen_sep
        if len(current_chunk) + len(piece) <= chunk_size:
            current_chunk += piece
        else:
            if current_chunk.strip():
                chunks.append(current_chunk.strip())
            # Handle overlap
            if chunk_overlap > 0 and len(current_chunk) > chunk_overlap:
                overlap_start = max(0, len(current_chunk) - chunk_overlap)
                current_chunk = current_chunk[overlap_start:] + piece
            else:
                current_chunk = piece

    if current_chunk.strip():
        chunks.append(current_chunk.strip())

    return chunks


class DocumentService:
    def process_file(
        self,
        filepath: str,
        original_filename: str,
        file_ext: str,
        document_id: Optional[str] = None
    ) -> tuple[Dict[str, Any], List[Dict[str, Any]]]:
        """
        Processes document or image file into metadata and chunks with complete metadata tags.
        Returns:
        (document_summary, list_of_chunk_dicts)
        """
        if not document_id:
            document_id = f"doc_{uuid.uuid4().hex[:12]}"

        logger.info(f"Processing file {original_filename} (Ext: {file_ext}, ID: {document_id})")

        pages_extracted = []
        file_type = file_ext.replace(".", "").lower()

        if file_ext == ".txt":
            with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                raw_text = f.read()
            pages_extracted = [{
                "page_number": 1,
                "text": clean_text(raw_text),
                "extraction_method": "direct_text"
            }]

        elif file_ext == ".pdf":
            pages_extracted = extract_text_from_pdf(filepath)

        elif file_ext in [".png", ".jpg", ".jpeg", ".webp"]:
            ocr_text = extract_text_from_image(filepath)
            file_type = "image"
            pages_extracted = [{
                "page_number": 1,
                "text": clean_text(ocr_text),
                "extraction_method": "ocr"
            }]
        else:
            raise ValueError(f"Unsupported file type: {file_ext}")

        all_chunks = []
        total_extracted_length = 0

        for page in pages_extracted:
            p_num = page.get("page_number", 1)
            p_text = page.get("text", "")
            ext_method = page.get("extraction_method", "direct_text")

            total_extracted_length += len(p_text)
            page_chunks = recursive_chunk_text(p_text, settings.CHUNK_SIZE, settings.CHUNK_OVERLAP)

            for idx, chunk_str in enumerate(page_chunks):
                chunk_id = f"{document_id}_p{p_num}_c{idx+1}"
                chunk_meta = {
                    "chunk_id": chunk_id,
                    "document_id": document_id,
                    "filename": original_filename,
                    "file_type": file_type,
                    "page_number": p_num,
                    "chunk_index": idx + 1,
                    "source": original_filename,
                    "extraction_method": ext_method,
                    "text": chunk_str
                }
                all_chunks.append(chunk_meta)

        document_summary = {
            "document_id": document_id,
            "filename": original_filename,
            "file_type": file_type,
            "num_pages": len(pages_extracted) if file_ext == ".pdf" else 1,
            "extracted_text_length": total_extracted_length,
            "num_chunks": len(all_chunks),
            "ingestion_status": "processed"
        }

        logger.info(f"Document {original_filename} processed into {len(all_chunks)} chunks.")
        return document_summary, all_chunks


document_service = DocumentService()
