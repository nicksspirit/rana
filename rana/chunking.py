from __future__ import annotations

import io
import re
from collections.abc import Callable
from dataclasses import dataclass

from PIL import Image

from rana.schemas import LineItem


@dataclass(frozen=True)
class ImageChunk:
    index: int
    y_start: int
    y_end: int
    image_bytes: bytes
    mime_type: str = "image/png"


def should_chunk(
    width: int,
    height: int,
    height_threshold: int = 1700,
    aspect_threshold: float = 2.2,
) -> bool:
    if width <= 0 or height <= 0:
        return False
    return height > height_threshold and (height / width) >= aspect_threshold


def _find_whitespace_split(gray: Image.Image, target_y: int, window: int = 80) -> int:
    """Find the brightest (least-ink) horizontal row within target_y +- window."""
    width, height = gray.size
    sample_w = min(width, 200)
    y_min = max(1, target_y - window)
    y_max = min(height - 1, target_y + window)
    if y_max <= y_min:
        return max(1, min(height - 1, target_y))

    band = gray.crop((0, y_min, width, y_max + 1)).resize(
        (sample_w, y_max - y_min + 1), Image.Resampling.BILINEAR
    )
    raw = band.tobytes()
    best_y = target_y
    best_brightness = -1
    for offset in range(y_max - y_min + 1):
        row_start = offset * sample_w
        row_sum = sum(raw[row_start : row_start + sample_w])
        if row_sum > best_brightness:
            best_brightness = row_sum
            best_y = y_min + offset
    return best_y


def _encode_png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def plan_chunk_ranges(
    width: int,
    height: int,
    find_split: Callable[[int], int] = lambda y: y,
    *,
    height_threshold: int = 1700,
    aspect_threshold: float = 2.2,
    target_height: int = 950,
    overlap: int = 140,
) -> tuple[tuple[int, int], ...]:
    """Compute overlapping (y_start, y_end) pixel ranges for a receipt image."""
    if not should_chunk(width, height, height_threshold, aspect_threshold):
        return ((0, height),)

    splits = [0]
    cursor = target_height
    while cursor < height - max(overlap, target_height // 3):
        split_y = find_split(cursor)
        if split_y <= splits[-1] + overlap:
            split_y = min(height, cursor)
        splits.append(split_y)
        cursor = split_y + target_height
    splits.append(height)

    ranges: list[tuple[int, int]] = []
    for idx in range(len(splits) - 1):
        y_start = 0 if idx == 0 else max(0, splits[idx] - overlap // 2)
        y_end = (
            height
            if idx == len(splits) - 2
            else min(height, splits[idx + 1] + overlap // 2)
        )
        ranges.append((y_start, y_end))
    return tuple(ranges)


def slice_receipt_image(
    image_bytes: bytes,
    *,
    mime_type: str = "image/png",
    height_threshold: int = 1700,
    aspect_threshold: float = 2.2,
    target_height: int = 950,
    overlap: int = 140,
) -> list[ImageChunk]:
    """Slice tall receipt images into overlapping PNG chunks along whitespace rows."""
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            width, height = img.size
            if not should_chunk(width, height, height_threshold, aspect_threshold):
                fmt = (img.format or "PNG").upper()
                mime = "image/jpeg" if fmt == "JPEG" else "image/png"
                return [
                    ImageChunk(
                        index=0,
                        y_start=0,
                        y_end=height,
                        image_bytes=image_bytes,
                        mime_type=mime,
                    )
                ]

            gray = img.convert("L")
            ranges = plan_chunk_ranges(
                width,
                height,
                find_split=lambda y: _find_whitespace_split(gray, y, window=80),
                height_threshold=height_threshold,
                aspect_threshold=aspect_threshold,
                target_height=target_height,
                overlap=overlap,
            )
            return [
                ImageChunk(
                    index=idx,
                    y_start=y_start,
                    y_end=y_end,
                    image_bytes=_encode_png(img.crop((0, y_start, width, y_end))),
                    mime_type="image/png",
                )
                for idx, (y_start, y_end) in enumerate(ranges)
            ]
    except Exception:
        # Fallback cleanly to a single full-image chunk so the pipeline never loses the
        # receipt.
        return [
            ImageChunk(
                index=0, y_start=0, y_end=0, image_bytes=image_bytes, mime_type=mime_type
            )
        ]


def _item_sig(item: LineItem) -> tuple[str, float | None]:
    norm = re.sub(r"^[a-z]\s+", "", item.name.lower().strip())
    norm_name = re.sub(r"[^a-z0-9]", "", norm)
    price = round(item.price, 2) if item.price is not None else None
    return norm_name, price


def dedupe_chunk_items(
    items_by_chunk: list[tuple[int, list[LineItem]]],
) -> list[LineItem]:
    """Deduplicate overlapping items at the boundary between adjacent chunks."""
    merged: list[LineItem] = []
    prev_tail_sigs: set[tuple[str, float | None]] = set()
    prev_chunk_idx: int | None = None

    for chunk_idx, chunk_items in items_by_chunk:
        if not chunk_items:
            prev_tail_sigs = set()
            prev_chunk_idx = chunk_idx
            continue

        # Only match against the head of an immediately adjacent chunk (up to first 6
        # items)
        # so genuine repeated items later in the same chunk or across failed gaps are
        # preserved.
        head_limit = min(6, len(chunk_items))
        is_adjacent = prev_chunk_idx is not None and chunk_idx == prev_chunk_idx + 1
        remaining_prev = set(prev_tail_sigs) if is_adjacent else set()
        kept_from_chunk: list[LineItem] = []
        for idx, item in enumerate(chunk_items):
            sig = _item_sig(item)
            if idx < head_limit and sig in remaining_prev and sig[0]:
                remaining_prev.remove(sig)
                continue
            kept_from_chunk.append(item)

        merged.extend(kept_from_chunk)
        prev_tail_sigs = {_item_sig(it) for it in chunk_items[-6:]}
        prev_chunk_idx = chunk_idx

    return merged
