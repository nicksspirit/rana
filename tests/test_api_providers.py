from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel

from rana.app import create_app
from rana.config import Settings
from rana.providers import MistralOcrProvider, build_receipt_agent
from rana.schemas import LineItem, ReceiptExtraction
from tests.conftest import StubProvider, make_readable_image


def test_default_pipeline_executes_offline_with_ocria_nano(app_factory) -> None:
    # Arrange
    local_stub = StubProvider(name="ocria-nano", kind="local")
    client, _, _ = app_factory(providers={"ocria-nano": local_stub})
    raw_bytes = make_readable_image(fmt="PNG", seed=40)

    # Act
    res = client.post(
        "/api/receipts", files={"file": ("offline.png", raw_bytes, "image/png")}
    )

    # Assert
    assert res.status_code == 201
    body = res.json()
    assert body["provider"] == "ocria-nano"
    assert body["fallback_from"] is None
    assert body["enrichment_error"] is None
    assert len(local_stub.calls) == 1


def test_get_providers_reports_all_registered_providers(tmp_path: Path) -> None:
    # Arrange
    settings = Settings(
        db_path=tmp_path / "rana.db",
        image_dir=tmp_path / "images",
    )
    app = create_app(settings=settings)
    with TestClient(app) as client:
        # Act
        res = client.get("/api/providers")

    # Assert
    assert res.status_code == 200
    providers = res.json()["providers"]
    names = {p["name"] for p in providers}
    assert {
        "ocria-nano",
        "ollama-cloud",
        "mistral-ocr",
        "gemini",
        "claude",
        "pydantic-ai",
    } <= names
    local = next(p for p in providers if p["name"] == "ocria-nano")
    assert local["configured"] is True
    assert local["is_default"] is True


def test_unconfigured_cloud_provider_falls_back_to_ocria_nano(
    app_factory, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    local_stub = StubProvider(name="ocria-nano", kind="local")
    client, _, _ = app_factory(
        providers={
            "ocria-nano": local_stub,
            "mistral-ocr": MistralOcrProvider(),
        }
    )
    raw_bytes = make_readable_image(fmt="PNG", seed=41)

    # Act
    res = client.post(
        "/api/receipts?provider=mistral-ocr",
        files={"file": ("r.png", raw_bytes, "image/png")},
    )

    # Assert
    assert res.status_code == 201
    body = res.json()
    assert body["status"] == "ok"
    assert body["provider"] == "ocria-nano"
    assert body["fallback_from"] == "mistral-ocr"
    assert body["enrichment_error"]
    assert len(local_stub.calls) == 1


def test_configured_cloud_provider_error_and_timeout_fall_back_to_ocria_nano(
    app_factory,
) -> None:
    # Arrange: connection error
    local_stub = StubProvider(name="ocria-nano", kind="local")
    err_cloud = StubProvider(
        name="ollama-cloud",
        kind="cloud",
        configured=True,
        error=ConnectionError("cloud unreachable"),
    )
    slow_cloud = StubProvider(
        name="gemini",
        kind="cloud",
        configured=True,
        delay_s=0.35,
    )
    client, _, _ = app_factory(
        providers={
            "ocria-nano": local_stub,
            "ollama-cloud": err_cloud,
            "gemini": slow_cloud,
        },
        provider_timeout_s=0.05,
    )

    # Act
    res_err = client.post(
        "/api/receipts?provider=ollama-cloud",
        files={"file": ("err.png", make_readable_image(seed=42), "image/png")},
    )
    res_timeout = client.post(
        "/api/receipts?provider=gemini",
        files={"file": ("slow.png", make_readable_image(seed=43), "image/png")},
    )

    # Assert
    for res, expected_from in ((res_err, "ollama-cloud"), (res_timeout, "gemini")):
        assert res.status_code == 201
        body = res.json()
        assert body["status"] == "ok"
        assert body["provider"] == "ocria-nano"
        assert body["fallback_from"] == expected_from
        assert body["enrichment_error"]
    assert len(local_stub.calls) == 2


def test_successful_pluggable_cloud_provider_updates_provider_on_receipt(
    app_factory,
) -> None:
    # Arrange
    cloud_ext = ReceiptExtraction(
        raw_text="CLOUD MARKET\nESPRESSO 4.25\nTOTAL 4.25",
        merchant="CLOUD MARKET",
        total=4.25,
        line_items=[LineItem(name="ESPRESSO", price=4.25, raw_line="ESPRESSO 4.25")],
        readable=True,
    )
    cloud_stub = StubProvider(
        name="gemini",
        kind="cloud",
        configured=True,
        result=cloud_ext,
    )
    local_stub = StubProvider(name="ocria-nano", kind="local")
    client, _, _ = app_factory(
        providers={"ocria-nano": local_stub, "gemini": cloud_stub},
    )
    raw_bytes = make_readable_image(fmt="PNG", seed=44)

    # Act
    res = client.post(
        "/api/receipts?provider=gemini",
        files={"file": ("cloud.png", raw_bytes, "image/png")},
    )

    # Assert
    assert res.status_code == 201
    body = res.json()
    assert body["status"] == "ok"
    assert body["provider"] == "gemini"
    assert body["fallback_from"] is None
    assert body["merchant"] == "CLOUD MARKET"
    assert body["total"] == pytest.approx(4.25)
    assert len(local_stub.calls) == 0


def test_pydantic_ai_agent_retries_invalid_output_and_supports_test_model() -> None:
    # Arrange: FunctionModel returns negative total on turn 1, valid total on turn 2.
    turns = {"count": 0}

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        turns["count"] += 1
        tool_name = info.output_tools[0].name
        if turns["count"] == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name=tool_name,
                        args={
                            "merchant": "ACME",
                            "total": -5.0,
                            "raw_text": "ACME TOTAL -5.00",
                        },
                    )
                ]
            )
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name=tool_name,
                    args={
                        "merchant": "ACME",
                        "total": 18.75,
                        "raw_text": "ACME TOTAL 18.75",
                    },
                )
            ]
        )

    agent = build_receipt_agent(FunctionModel(model_fn))

    # Act
    res = agent.run_sync("Extract receipt")

    # Assert
    assert turns["count"] == 2
    assert isinstance(res.output, ReceiptExtraction)
    assert res.output.merchant == "ACME"
    assert res.output.total == pytest.approx(18.75)

    # TestModel also produces a valid ReceiptExtraction.
    test_agent = build_receipt_agent(TestModel())
    test_res = test_agent.run_sync("Extract receipt")
    assert isinstance(test_res.output, ReceiptExtraction)


def test_reprocess_without_items_keeps_previous_items(app_factory) -> None:
    # Arrange
    local_stub = StubProvider(name="ocria-nano", kind="local")
    empty = StubProvider(
        name="mistral-ocr",
        kind="cloud",
        result=ReceiptExtraction(merchant="Shop", total=4.88, raw_text="Shop"),
    )
    client, _, _ = app_factory(providers={"ocria-nano": local_stub, "mistral-ocr": empty})
    raw_bytes = make_readable_image(fmt="PNG", seed=43)
    before = client.post(
        "/api/receipts", files={"file": ("r.png", raw_bytes, "image/png")}
    ).json()

    # Act
    res = client.post(f"/api/receipts/{before['id']}/reprocess?provider=mistral-ocr")

    # Assert
    body = res.json()
    assert len(body["line_items"]) == len(before["line_items"]) > 0
    assert body["provider"] == "ocria-nano"
    assert body["fallback_from"] == "mistral-ocr"
