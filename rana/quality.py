from __future__ import annotations

import io
import re
from dataclasses import dataclass

from PIL import Image, ImageFilter, ImageStat, UnidentifiedImageError

from rana.schemas import ReceiptExtraction

NON_RECEIPT_REASON = "Could not identify merchant, line items, or total."


@dataclass(frozen=True)
class ImageQualityMetrics:
    width: int
    height: int
    mean_luma: float = 0.0
    std_luma: float = 0.0
    edge_mean: float = 0.0
    edge_std: float = 0.0


def evaluate_image_metrics(m: ImageQualityMetrics) -> tuple[bool, str | None]:
    if m.width < 80 or m.height < 80:
        return False, f"Image too small ({m.width}x{m.height}px) to read a receipt."
    if m.mean_luma < 25.0:
        return False, "Image is too dark to read."
    if m.std_luma < 10.0:
        return False, "Image is blank or lacks contrast."
    if m.mean_luma > 250.0 and m.std_luma < 15.0:
        return False, "Image is overexposed or blank white."
    if m.edge_std < 25.0 or m.edge_mean < 5.0:
        return False, "Image is too blurry to read text."
    return True, None


def assess_image_quality(image_bytes: bytes) -> tuple[bool, str | None]:
    """Pure-Pillow pre-OCR image quality check (size, brightness, contrast, blur)."""
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            width, height = img.size
            if width < 80 or height < 80:
                return evaluate_image_metrics(
                    ImageQualityMetrics(width=width, height=height)
                )
            gray = img.convert("L")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return False, f"Could not decode image: {exc}"

    stat = ImageStat.Stat(gray)
    # Normalize blur sampling to a fixed max dimension so scans and 12MP photos share
    # scale.
    sample = gray.copy()
    sample.thumbnail((600, 600), Image.Resampling.BILINEAR)
    edge_stat = ImageStat.Stat(sample.filter(ImageFilter.FIND_EDGES))

    return evaluate_image_metrics(
        ImageQualityMetrics(
            width=width,
            height=height,
            mean_luma=stat.mean[0],
            std_luma=stat.stddev[0],
            edge_mean=edge_stat.mean[0],
            edge_std=edge_stat.stddev[0],
        )
    )


def assess_extraction_readability(
    extraction: ReceiptExtraction, raw_text: str
) -> tuple[bool, str | None]:
    """Check whether OCR output contains enough usable receipt signal."""
    alnum_count = len(re.findall(r"[A-Za-z0-9]", raw_text or ""))
    if alnum_count < 12:
        return False, "OCR extracted too little readable text."

    if extraction.total is None and not extraction.line_items and not extraction.merchant:
        return False, NON_RECEIPT_REASON

    return True, None
