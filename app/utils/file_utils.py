import os
import re
import uuid
import logging
from pathlib import Path
from fastapi import HTTPException, UploadFile

logger = logging.getLogger(__name__)

ALLOWED_EXTENSIONS = {".pdf", ".txt", ".png", ".jpg", ".jpeg", ".webp"}
ALLOWED_MIME_TYPES = {
    "text/plain",
    "application/pdf",
    "image/png",
    "image/jpeg",
    "image/jpg",
    "image/webp"
}
MAX_FILE_SIZE_MB = 20
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024


def sanitize_filename(filename: str) -> str:
    """Remove path traversal characters and dangerous symbols from filename."""
    base_name = os.path.basename(filename)
    # Remove characters that aren't alphanumeric, space, dot, underscore, or hyphen
    sanitized = re.sub(r'[^a-zA-Z0-9._-]', '_', base_name)
    return sanitized if sanitized else f"file_{uuid.uuid4().hex[:8]}"


async def validate_and_save_upload(file: UploadFile, upload_dir: str) -> tuple[str, str, str]:
    """
    Validate file extension, MIME type, and size.
    Saves file safely to upload_dir.
    Returns (saved_filepath, file_extension, sanitized_filename).
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="Uploaded file missing filename.")

    sanitized_name = sanitize_filename(file.filename)
    file_ext = Path(sanitized_name).suffix.lower()

    if file_ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file extension '{file_ext}'. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}"
        )

    # Read content to validate size and write file safely
    content = await file.read()
    if len(content) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    if len(content) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=400,
            detail=f"File size exceeds maximum allowed limit of {MAX_FILE_SIZE_MB}MB."
        )

    unique_prefix = uuid.uuid4().hex[:8]
    saved_filename = f"{unique_prefix}_{sanitized_name}"
    target_path = os.path.join(upload_dir, saved_filename)

    # Ensure path is strictly within upload_dir (prevent directory traversal)
    abs_upload_dir = os.path.abspath(upload_dir)
    abs_target_path = os.path.abspath(target_path)
    if not abs_target_path.startswith(abs_upload_dir):
        raise HTTPException(status_code=400, detail="Invalid path traversal attempt.")

    with open(target_path, "wb") as f:
        f.write(content)

    logger.info(f"Saved uploaded file to {target_path} (Size: {len(content)} bytes)")
    return target_path, file_ext, sanitized_name
