import os
import pytest
from PIL import Image, ImageDraw, ImageFont
from app.services.ocr_service import ocr_service, extract_text_from_image


def test_ocr_service_preprocesses_image(tmp_path):
    # Create test image
    img_path = os.path.join(tmp_path, "sample_test.png")
    img = Image.new("RGB", (300, 100), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((10, 30), "ABC Technologies Chennai", fill=(0, 0, 0))
    img.save(img_path)

    extracted = extract_text_from_image(str(img_path))
    assert isinstance(extracted, str)
