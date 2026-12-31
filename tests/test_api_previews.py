import io

import pytest
from PIL import Image

from tests.conftest import make_readable_image


def photo_files(*, preview_format="JPEG", rotation=Image.Transpose.ROTATE_90):
    original = make_readable_image(width=480, height=320, seed=20)
    out = io.BytesIO()
    with Image.open(io.BytesIO(original)) as image:
        image.transpose(rotation).save(out, format=preview_format)
    preview_mime = "image/jpeg" if preview_format == "JPEG" else "image/png"
    return {
        "file": ("sideways.png", original, "image/png"),
        "cropped_file": ("upright", out.getvalue(), preview_mime),
    }


@pytest.mark.parametrize("fmt", ["JPEG", "PNG"])
def test_receipt_preview_serves_the_saved_upright_copy(app_factory, fmt):
    # Arrange
    client, settings, _ = app_factory()
    photos = photo_files(preview_format=fmt)
    receipt = client.post("/api/receipts", files=photos).json()
    reopened, _, _ = app_factory()

    # Act
    preview = reopened.get(f"/api/receipts/{receipt['id']}/preview")

    # Assert
    _, adjusted_bytes, mime_type = photos["cropped_file"]
    assert preview.status_code == 200
    assert preview.headers["content-type"] == mime_type
    assert preview.content == adjusted_bytes
    assert reopened.get(receipt["image_url"]).content == photos["file"][1]
    assert [path.read_bytes() for path in settings.image_dir.glob("*.preview.*")] == [
        adjusted_bytes
    ]


def test_highlight_dimensions_match_the_upright_preview(app_factory):
    # Arrange
    client, _, _ = app_factory()
    receipt = client.post("/api/receipts", files=photo_files()).json()

    # Act
    highlights = client.get(f"/api/receipts/{receipt['id']}/highlights")

    # Assert
    assert highlights.status_code == 200
    assert (highlights.json()["image_width"], highlights.json()["image_height"]) == (
        320, 480
    )


def test_retake_can_update_orientation_without_changing_the_original(app_factory):
    # Arrange
    client, settings, _ = app_factory()
    photos = photo_files()
    receipt = client.post("/api/receipts", files=photos).json()
    replacement = photo_files(preview_format="PNG", rotation=Image.Transpose.ROTATE_270)
    url = f"/api/receipts/{receipt['id']}"

    # Act
    retake = client.post(f"{url}/retake", files=replacement)

    # Assert
    assert retake.status_code == 200
    assert retake.json()["image_sha256"] == receipt["image_sha256"]
    assert client.get(f"{url}/preview").content == replacement["cropped_file"][1]
    assert not list(settings.image_dir.glob("*.preview.jpg"))


def test_retake_with_the_original_and_no_adjustment_restores_its_preview(app_factory):
    # Arrange
    client, settings, _ = app_factory()
    photos = photo_files()
    receipt = client.post("/api/receipts", files=photos).json()
    url = f"/api/receipts/{receipt['id']}"

    # Act
    restored = client.post(f"{url}/retake", files={"file": photos["file"]})

    # Assert
    assert restored.status_code == 200
    assert restored.json()["id"] == receipt["id"]
    assert client.get(f"{url}/preview").content == photos["file"][1]
    assert not list(settings.image_dir.glob("*.preview.*"))


def test_reattaching_the_original_keeps_the_saved_orientation(app_factory):
    # Arrange
    client, settings, _ = app_factory()
    photos = photo_files()
    receipt = client.post("/api/receipts", files=photos).json()
    (settings.image_dir / receipt["image_path"]).unlink()
    url = f"/api/receipts/{receipt['id']}"

    # Act
    reattached = client.post(f"{url}/reattach", files={"file": photos["file"]})

    # Assert
    assert reattached.status_code == 200
    assert client.get(f"{url}/preview").content == photos["cropped_file"][1]
    assert client.get(receipt["image_url"]).content == photos["file"][1]


def test_deleting_a_receipt_removes_its_upright_copy(app_factory):
    # Arrange
    client, settings, _ = app_factory()
    receipt = client.post("/api/receipts", files=photo_files()).json()

    # Act
    deleted = client.delete(f"/api/receipts/{receipt['id']}")

    # Assert
    assert deleted.status_code == 200
    assert list(settings.image_dir.iterdir()) == []


def test_missing_upright_copy_falls_back_to_the_original(app_factory):
    # Arrange
    client, settings, _ = app_factory()
    photos = photo_files()
    receipt = client.post("/api/receipts", files=photos).json()
    next(settings.image_dir.glob("*.preview.jpg")).unlink()

    # Act
    preview = client.get(f"/api/receipts/{receipt['id']}/preview")

    # Assert
    assert preview.status_code == 200
    assert preview.headers["content-type"] == "image/png"
    assert preview.content == photos["file"][1]


def test_restoring_a_backup_restores_the_upright_preview(app_factory):
    # Arrange
    client, settings, _ = app_factory()
    photos = photo_files()
    receipt = client.post("/api/receipts", files=photos).json()
    backup = client.get("/api/backup/export").content
    next(settings.image_dir.glob("*.preview.jpg")).unlink()

    # Act
    restored = client.post(
        "/api/backup/restore", files={"file": ("backup.zip", backup, "application/zip")}
    )

    # Assert
    assert restored.status_code == 200
    assert client.get(f"/api/receipts/{receipt['id']}/preview").content == (
        photos["cropped_file"][1]
    )
