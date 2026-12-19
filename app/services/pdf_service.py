import os
import logging
from typing import List, Dict, Any, Tuple
from app.services.ocr_service import extract_text_from_image

logger = logging.getLogger(__name__)


def extract_text_from_pdf(pdf_path: str, temp_img_dir: str = "data/extracted") -> List[Dict[str, Any]]:
    """
    Extract text from PDF pages using pdfplumber/pypdf.
    If a page contains scanned/image content with little selectable text, automatically runs OCR.

    Returns list of page dicts:
    [
        {"page_number": 1, "text": "...", "extraction_method": "direct_text" | "ocr"},
        ...
    ]
    """
    pages_data = []
    os.makedirs(temp_img_dir, exist_ok=True)

    try:
        import pdfplumber

        with pdfplumber.open(pdf_path) as pdf:
            total_pages = len(pdf.pages)
            logger.info(f"Extracting text from PDF {pdf_path} ({total_pages} pages)")

            for idx, page in enumerate(pdf.pages):
                page_num = idx + 1
                text = page.extract_text() or ""
                clean_text = text.strip()

                # If selectable text is sparse (< 30 characters), attempt page OCR fallback
                if len(clean_text) < 30:
                    logger.info(f"Page {page_num} of {pdf_path} has sparse text ({len(clean_text)} chars). Attempting OCR fallback...")
                    try:
                        # Render page image
                        img_filename = f"pdf_page_{os.path.basename(pdf_path)}_{page_num}.png"
                        img_path = os.path.join(temp_img_dir, img_filename)
                        page_image = page.to_image(resolution=200)
                        page_image.save(img_path)

                        ocr_text = extract_text_from_image(img_path)
                        if len(ocr_text) > len(clean_text):
                            clean_text = ocr_text
                            pages_data.append({
                                "page_number": page_num,
                                "text": clean_text,
                                "extraction_method": "ocr"
                            })
                        else:
                            pages_data.append({
                                "page_number": page_num,
                                "text": clean_text,
                                "extraction_method": "direct_text"
                            })

                        # Clean up temp image
                        if os.path.exists(img_path):
                            os.remove(img_path)
                    except Exception as e:
                        logger.warning(f"OCR fallback failed on page {page_num} of {pdf_path}: {e}")
                        pages_data.append({
                            "page_number": page_num,
                            "text": clean_text,
                            "extraction_method": "direct_text"
                        })
                else:
                    pages_data.append({
                        "page_number": page_num,
                        "text": clean_text,
                        "extraction_method": "direct_text"
                    })

        return pages_data

    except Exception as e:
        logger.warning(f"pdfplumber extraction failed for {pdf_path}: {e}. Trying pypdf fallback...")
        return _extract_pdf_pypdf_fallback(pdf_path)


def _extract_pdf_pypdf_fallback(pdf_path: str) -> List[Dict[str, Any]]:
    """Fallback PDF text extractor using pypdf."""
    pages_data = []
    try:
        from pypdf import PdfReader
        reader = PdfReader(pdf_path)
        for idx, page in enumerate(reader.pages):
            page_num = idx + 1
            text = page.extract_text() or ""
            pages_data.append({
                "page_number": page_num,
                "text": text.strip(),
                "extraction_method": "pypdf_text"
            })
        return pages_data
    except Exception as err:
        logger.error(f"pypdf extraction failed for {pdf_path}: {err}")
        raise ValueError(f"Could not extract text from corrupted or locked PDF file: {pdf_path}")
