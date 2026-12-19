import os
import logging
from typing import Optional
from PIL import Image, ImageOps

logger = logging.getLogger(__name__)


class OCRService:
    def __init__(self):
        self._easyocr_reader = None
        self._tesseract_available = None
        self._configure_tesseract()

    def _configure_tesseract(self):
        """Check for Tesseract executable on system and configure pytesseract if found."""
        try:
            import pytesseract

            # Common Windows Tesseract paths
            win_paths = [
                r"C:\Program Files\Tesseract-OCR\tesseract.exe",
                r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
                os.environ.get("TESSERACT_CMD", "")
            ]

            # Check if default works or if one of the standard Windows paths exists
            tess_cmd = pytesseract.pytesseract.tesseract_cmd
            if not os.path.exists(tess_cmd):
                for p in win_paths:
                    if p and os.path.exists(p):
                        pytesseract.pytesseract.tesseract_cmd = p
                        logger.info(f"Configured Tesseract executable path: {p}")
                        break

            self._tesseract_available = True
        except ImportError:
            logger.warning("pytesseract library not installed.")
            self._tesseract_available = False

    def _get_easyocr_reader(self):
        """Lazy initializer for EasyOCR reader."""
        if self._easyocr_reader is None:
            try:
                import easyocr
                logger.info("Initializing EasyOCR Reader (CPU mode)...")
                self._easyocr_reader = easyocr.Reader(['en'], gpu=False)
            except Exception as e:
                logger.error(f"Failed to initialize EasyOCR: {e}")
                self._easyocr_reader = False
        return self._easyocr_reader

    def preprocess_image(self, image: Image.Image) -> Image.Image:
        """Preprocess image for better OCR accuracy (convert mode, auto-contrast)."""
        if image.mode != "RGB":
            image = image.convert("RGB")
        # Auto rotate based on EXIF tag if present
        image = ImageOps.exif_transpose(image)
        return image

    def extract_text_from_image(self, image_path: str) -> str:
        """
        Extract text from an image file using Tesseract OCR with fallback to EasyOCR.
        Returns extracted text string.
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image file not found: {image_path}")

        logger.info(f"Running OCR on image: {image_path}")
        extracted_text = ""

        try:
            pil_img = Image.open(image_path)
            pil_img = self.preprocess_image(pil_img)
        except Exception as e:
            logger.error(f"Failed to open image for OCR {image_path}: {e}")
            return ""

        # Strategy 1: Pytesseract
        if self._tesseract_available:
            try:
                import pytesseract
                extracted_text = pytesseract.image_to_string(pil_img, lang='eng')
                if extracted_text and len(extracted_text.strip()) > 5:
                    logger.info(f"Tesseract OCR extracted {len(extracted_text)} characters from {image_path}")
                    return extracted_text.strip()
            except Exception as e:
                logger.warning(f"Tesseract OCR failed on {image_path}: {e}. Trying fallback...")

        # Strategy 2: EasyOCR
        reader = self._get_easyocr_reader()
        if reader and reader is not False:
            try:
                results = reader.readtext(image_path, detail=0)
                extracted_text = "\n".join(results)
                if extracted_text and len(extracted_text.strip()) > 0:
                    logger.info(f"EasyOCR extracted {len(extracted_text)} characters from {image_path}")
                    return extracted_text.strip()
            except Exception as e:
                logger.error(f"EasyOCR failed on {image_path}: {e}")

        if not extracted_text.strip():
            logger.warning(f"No text extracted from image {image_path}")

        return extracted_text.strip()


# Global service instance
ocr_service = OCRService()


def extract_text_from_image(image_path: str) -> str:
    """Module-level function interface for OCR extraction."""
    return ocr_service.extract_text_from_image(image_path)
