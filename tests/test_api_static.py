from __future__ import annotations

import pytest


@pytest.mark.parametrize("path", ["/", "/sw.js", "/static/app.js", "/static/queue.js"])
def test_app_files_are_revalidated_after_a_deploy(app_factory, path: str) -> None:
    # Arrange
    client, _, _ = app_factory()

    # Act
    res = client.get(path)

    # Assert
    assert res.status_code == 200
    assert res.headers["cache-control"] == "no-cache"
