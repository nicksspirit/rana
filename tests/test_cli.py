from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rana.cli import main
from tests.conftest import make_readable_image


def test_import_sends_a_local_folder_to_the_server(
    app_factory, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Arrange
    client, _, _ = app_factory()
    folder = tmp_path / "scans"
    folder.mkdir()
    (folder / "a.png").write_bytes(make_readable_image(seed=1))

    # Act
    code = main(["import", str(folder)], client=client)

    # Assert
    assert code == 0
    assert "completed" in capsys.readouterr().out
    assert len(client.get("/api/receipts").json()["receipts"]) == 1


def test_import_of_a_missing_folder_reports_the_server_error(
    app_factory, tmp_path: Path
) -> None:
    client, _, _ = app_factory()

    with pytest.raises(SystemExit, match="does not exist"):
        main(["import", str(tmp_path / "nope")], client=client)


@pytest.mark.parametrize(
    ("host", "headers"),
    [
        ("100.64.0.7", {}),
        ("192.168.0.20", {}),
        ("100.64.0.7", {"x-forwarded-for": "127.0.0.1"}),
        ("127.0.0.1", {"x-forwarded-for": "100.64.0.7"}),
        ("127.0.0.1", {"origin": "http://evil.example"}),
    ],
)
def test_folder_import_is_refused_unless_it_comes_from_a_local_command(
    app_factory, tmp_path: Path, host: str, headers: dict[str, str]
) -> None:
    # Arrange
    local, _, _ = app_factory()
    remote = TestClient(local.app, client=(host, 50000), headers=headers)
    payload = {"folder_path": str(tmp_path)}

    # Act
    responses = [
        remote.post("/api/batches", json=payload),
        remote.post("/api/batches/1/resume"),
        remote.get("/api/batches"),
        remote.get("/api/batches/1"),
    ]

    # Assert
    assert [r.status_code for r in responses] == [403] * 4
    assert local.get("/api/batches").json()["total"] == 0
