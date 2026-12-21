from __future__ import annotations

import subprocess
from pathlib import Path

from tests.conftest import make_readable_image


def test_health_endpoint_for_reconnect_detection(app_factory) -> None:
    # Arrange
    client, _, _ = app_factory()

    # Act
    res = client.get("/api/health")

    # Assert
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["offline_ready"] is True
    assert body["default_provider"] == "ocria-nano"


def test_idempotent_resubmission_via_api(app_factory) -> None:
    # Arrange
    client, _, _ = app_factory()
    payload = make_readable_image(fmt="JPEG", seed=11)

    # Act
    first = client.post(
        "/api/receipts", files={"file": ("cap.jpg", payload, "image/jpeg")}
    )
    second = client.post(
        "/api/receipts", files={"file": ("cap.jpg", payload, "image/jpeg")}
    )

    # Assert
    assert first.status_code == 201
    assert second.status_code == 200
    assert first.json()["id"] == second.json()["id"]
    assert second.json()["duplicate"] is True
    assert client.get("/api/receipts").json()["total"] == 1


def test_pwa_queue_node_test_suite() -> None:
    # Arrange
    repo_root = Path(__file__).resolve().parent.parent

    # Act
    proc = subprocess.run(
        ["node", "--test", "tests/test_pwa_queue.mjs"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )

    # Assert
    assert proc.returncode == 0, f"node --test failed:\n{proc.stdout}\n{proc.stderr}"
