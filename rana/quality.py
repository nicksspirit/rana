from __future__ import annotations

import io
import re

from PIL import Image, ImageFilter, ImageStat, UnidentifiedImageError

from rana.schemas import ReceiptExtraction


def assess_image_quality(image_bytes: bytes) -> tuple[bool, str | None]:
    """Pure-Pillow pre-OCR image quality check (dimensions, brightness, contrast, blur)."""
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            width, height = img.size
            if width < 80 or height < 80:
                return False, f"Image too small ({width}x{height}px) to read a receipt."
            gray = img.convert("L")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return False, f"Could not decode image: {exc}"

    stat = ImageStat.Stat(gray)
    mean_luma = stat.mean[0]
    std_luma = stat.stddev[0]

    if mean_luma < 25.0:
        return False, "Image is too dark to read."
    if std_luma < 10.0:
        return False, "Image is blank or lacks contrast."
    if mean_luma > 250.0 and std_luma < 15.0:
        return False, "Image is overexposed or blank white."

    # Normalize blur sampling to a fixed max dimension so scans and 12MP photos share scale.
    sample = gray.copy()
    sample.thumbnail((600, 600), Image.Resampling.BILINEAR)
    edge_stat = ImageStat.Stat(sample.filter(ImageFilter.FIND_EDGES))
    if edge_stat.stddev[0] < 25.0 or edge_stat.mean[0] < 5.0:
        return False, "Image is too blurry to read text."

    return True, None


def assess_extraction_readability(
    extraction: ReceiptExtraction, raw_text: str
) -> tuple[bool, str | None]:
    """Check whether OCR output contains enough usable receipt signal."""
    alnum_count = len(re.findall(r"[A-Za-z0-9]", raw_text or ""))
    if alnum_count < 12:
        return False, "OCR extracted too little readable text."

    if extraction.total is None and not extraction.line_items and not extraction.merchant:
        return False, "Could not identify merchant, line items, or total."

    return True, None
