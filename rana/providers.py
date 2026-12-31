from __future__ import annotations

import base64
import concurrent.futures
import io
import json
import os
import re
import threading
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

from PIL import Image
from pydantic import BaseModel, ConfigDict, Field
from pydantic_ai import Agent, BinaryContent, ModelRetry, PromptedOutput, UsageLimits

from rana.config import LOCAL_PROVIDER_NAME, Settings
from rana.parser import parse_receipt_text
from rana.schemas import ReceiptExtraction, normalize_extraction_dict


class ProviderError(RuntimeError):
    """Raised when an OCR or vision provider fails."""


class ProviderTimeoutError(ProviderError):
    """Raised when an OCR or vision provider exceeds its timeout."""


@runtime_checkable
class ReceiptProvider(Protocol):
    name: str
    kind: Literal["local", "cloud"]

    def status(self) -> tuple[bool, str]: ...

    def extract(
        self, image_bytes: bytes, mime_type: str, *, timeout_s: float = 30.0
    ) -> ReceiptExtraction: ...


@dataclass(frozen=True)
class ProviderRunResult:
    extraction: ReceiptExtraction
    provider_used: str
    fallback_from: str | None = None
    enrichment_error: str | None = None


@dataclass(frozen=True)
class ProviderRoutePlan:
    provider_name: str
    fallback_from: str | None = None
    enrichment_error: str | None = None


def plan_provider_route(
    requested_provider: str | None,
    *,
    default_provider: str,
    enrichment_enabled: bool,
    target_status: tuple[bool, str] | None,
) -> ProviderRoutePlan:
    target = requested_provider or default_provider
    if target == LOCAL_PROVIDER_NAME:
        return ProviderRoutePlan(provider_name=LOCAL_PROVIDER_NAME)
    if requested_provider is None and not enrichment_enabled:
        return ProviderRoutePlan(
            provider_name=LOCAL_PROVIDER_NAME,
            fallback_from=target,
            enrichment_error="Cloud enrichment disabled; used offline baseline",
        )
    if target_status is None:
        return ProviderRoutePlan(
            provider_name=LOCAL_PROVIDER_NAME,
            fallback_from=target,
            enrichment_error=f"Unknown provider {target!r}",
        )
    configured, detail = target_status
    if not configured:
        return ProviderRoutePlan(
            provider_name=LOCAL_PROVIDER_NAME,
            fallback_from=target,
            enrichment_error=f"{target} not configured: {detail}",
        )
    return ProviderRoutePlan(provider_name=target)


_NESTED_ITEM_RULE = (
    "If an item is followed by discount lines and a 'Final Price', return one item "
    "whose price is the Final Price, with list_price the price before discounts and "
    "discount the discounts added up; never return 'Final Price' as its own item."
)

_VISION_PROMPT = (
    "Extract this receipt image into the ReceiptExtraction JSON schema. "
    "Keep line item names verbatim (shorthand is fine), parse numeric amounts, "
    "give each item price as the amount for the whole line, not the unit price, "
    "never invent missing items or totals, and do not include phone numbers or "
    "loyalty numbers. " + _NESTED_ITEM_RULE
)


def _parse_json_reply(text: str) -> dict[str, Any]:
    """Parse JSON from a model reply that may include markdown fences or prose."""
    body = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", (text or "").strip())
    try:
        parsed = json.loads(body)
    except json.JSONDecodeError:
        start, end = body.find("{"), body.rfind("}")
        if start == -1 or end <= start:
            raise
        parsed = json.loads(body[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("Expected JSON object")
    return parsed


class _MistralLineItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    price: float | None = Field(
        description=(
            "Amount for the whole line (quantity times unit price); the Final Price "
            "when the item has discounts"
        )
    )
    quantity: float | None
    unit: str | None
    list_price: float | None = Field(
        description="Price before discounts, only when a Final Price is printed"
    )
    discount: float | None = Field(
        description="Sum of the discounts printed for this item, if any"
    )


class _MistralReceipt(BaseModel):
    """Annotation format for Mistral OCR: no defaults, so every key is required."""

    model_config = ConfigDict(extra="forbid")

    merchant: str | None
    address: str | None
    receipt_date: str | None
    subtotal: float | None
    tax: float | None
    fees: float | None
    total: float | None
    card_last4: str | None
    line_items: list[_MistralLineItem]


def _priced_count(extraction: ReceiptExtraction) -> int:
    return sum(1 for item in extraction.line_items if item.price is not None)


def _use_line_totals(extraction: ReceiptExtraction) -> ReceiptExtraction:
    """Multiply unit prices out, but only when that is what makes the receipt add up."""
    as_read = sum(it.price or 0 for it in extraction.line_items)
    multiplied = [
        it.model_copy(update={"price": round(it.price * it.quantity, 2)})
        if it.price is not None and it.quantity and it.quantity > 1
        else it
        for it in extraction.line_items
    ]
    extended = sum(it.price or 0 for it in multiplied)
    targets = [t for t in (extraction.subtotal, extraction.total) if t is not None]
    if any(abs(extended - t) <= 0.05 for t in targets) and not any(
        abs(as_read - t) <= 0.05 for t in targets
    ):
        return extraction.model_copy(update={"line_items": multiplied})
    return extraction


def _merge_mistral_reply(annotation: str | None, markdown: str) -> ReceiptExtraction:
    """Use the annotation, backed by the parsed markdown when it lost line items."""
    parsed = parse_receipt_text(markdown)
    if not annotation:
        if not _priced_count(parsed):
            raise ProviderError("Mistral OCR returned empty document_annotation.")
        return parsed
    data = normalize_extraction_dict(_parse_json_reply(annotation))
    data["raw_text"] = data.get("raw_text") or markdown
    extraction = ReceiptExtraction.model_validate(data)
    if _priced_count(parsed) <= _priced_count(extraction):
        return _use_line_totals(extraction)
    updates: dict[str, Any] = {"line_items": parsed.line_items}
    for key in ("merchant", "address", "receipt_date", "subtotal", "tax", "total"):
        if getattr(extraction, key) is None:
            updates[key] = getattr(parsed, key)
    return extraction.model_copy(update=updates)


class OcriaNanoProvider:
    name: str = "ocria-nano"
    kind: Literal["local", "cloud"] = "local"

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._preview_lock = threading.Lock()
        self._parser: Any = None
        self._highlight_parser: Any = None
        self._preview_parser: Any = None

    def _get_parser(self) -> Any:
        with self._lock:
            if self._parser is None:
                from liteparse import LiteParse

                self._parser = LiteParse(
                    ocr_backend="ocria-nano", output_format="text", quiet=True
                )
            return self._parser

    def _get_highlight_parser(self) -> Any:
        with self._lock:
            if self._highlight_parser is None:
                from liteparse import LiteParse

                self._highlight_parser = LiteParse(
                    ocr_backend="ocria-nano",
                    output_format="json",
                    emit_word_boxes=True,
                    quiet=True,
                )
            return self._highlight_parser

    def _get_preview_parser(self) -> Any:
        with self._preview_lock:
            if self._preview_parser is None:
                from liteparse import LiteParse

                self._preview_parser = LiteParse(
                    ocr_enabled=False,
                    extract_screenshots=True,
                    max_pages=1,
                    dpi=150,
                    quiet=True,
                )
            return self._preview_parser

    def render_pdf_preview(self, pdf_bytes: bytes) -> bytes:
        parser = self._get_preview_parser()
        with self._preview_lock:
            result = parser.parse(pdf_bytes)
        screenshots = getattr(result, "screenshots", None) or []
        if not screenshots:
            raise ValueError("No preview screenshot generated for PDF")
        first = screenshots[0]
        return bytes(first.image_bytes if hasattr(first, "image_bytes") else first)

    def status(self) -> tuple[bool, str]:
        return True, "local CPU, offline"

    def extract(
        self, image_bytes: bytes, mime_type: str, *, timeout_s: float = 30.0
    ) -> ReceiptExtraction:
        parser = self._get_parser()
        with self._lock:
            result = parser.parse(image_bytes)
        raw_text = (result.text or "").strip()
        return parse_receipt_text(raw_text)

    def extract_highlights(
        self,
        image_bytes: bytes,
        mime_type: str = "image/png",
    ) -> tuple[int, int, list[dict[str, Any]]]:
        img_w, img_h = 0, 0
        if mime_type != "application/pdf":
            with Image.open(io.BytesIO(image_bytes)) as img:
                img_w, img_h = img.size

        parser = self._get_highlight_parser()
        with self._lock:
            result = parser.parse(image_bytes)

        if not result.pages:
            return img_w, img_h, []

        page = result.pages[0]
        page_w = float(page.width or 0)
        page_h = float(page.height or 0)
        if mime_type == "application/pdf":
            img_w, img_h = int(round(page_w)), int(round(page_h))
        if page_w <= 0 or page_h <= 0:
            return img_w, img_h, []

        boxes: list[dict[str, Any]] = []
        for item in page.text_items or []:
            text = (getattr(item, "text", None) or "").strip()
            if not text:
                continue
            x = max(0.0, min(1.0, float(item.x) / page_w))
            y = max(0.0, min(1.0, float(item.y) / page_h))
            w = max(0.0, min(1.0 - x, float(item.width) / page_w))
            h = max(0.0, min(1.0 - y, float(item.height) / page_h))
            conf_raw = getattr(item, "confidence", None)
            conf = round(float(conf_raw), 4) if conf_raw is not None else None
            boxes.append(
                {
                    "x": round(x, 6),
                    "y": round(y, 6),
                    "w": round(w, 6),
                    "h": round(h, 6),
                    "text": text,
                    "confidence": conf,
                }
            )
        return img_w, img_h, boxes


def build_receipt_agent(
    model: Any,
    *,
    use_prompted_output: bool = False,
) -> Agent[None, ReceiptExtraction]:
    output_type: Any = (
        PromptedOutput(ReceiptExtraction) if use_prompted_output else ReceiptExtraction
    )
    agent: Agent[None, ReceiptExtraction] = Agent(
        model,
        output_type=output_type,
        retries={"output": 2},
        instructions=(
            "You are a receipt extraction assistant. Extract merchant, address, "
            "receipt_date, "
            "subtotal, tax, fees, total, card_last4, line_items, and raw_text "
            "accurately. "
            "Never invent items or totals. Omit phone numbers and loyalty/rewards "
            "numbers. " + _NESTED_ITEM_RULE
        ),
    )

    @agent.output_validator
    def _validate_receipt(data: ReceiptExtraction) -> ReceiptExtraction:
        if data.total is not None and data.total < 0:
            raise ModelRetry("Total cannot be negative; re-check the receipt total.")
        if any(not item.name.strip() for item in data.line_items):
            raise ModelRetry("All line items must have a non-empty name.")
        return data

    return agent


class PydanticAIVisionProvider:
    kind: Literal["local", "cloud"] = "cloud"

    def __init__(
        self,
        name: str,
        model_spec: str | None = None,
        *,
        api_key_envs: tuple[str, ...] = (),
        use_prompted_output: bool | None = None,
    ) -> None:
        self.name = name
        self.model_spec = model_spec
        self.api_key_envs = api_key_envs
        self.use_prompted_output = use_prompted_output

    def status(self) -> tuple[bool, str]:
        if not self.model_spec:
            return False, "model not configured"
        if self.api_key_envs and not any(os.getenv(k) for k in self.api_key_envs):
            return False, f"set {' or '.join(self.api_key_envs)} to enable"
        return True, f"Pydantic AI ({self.model_spec})"

    def extract(
        self, image_bytes: bytes, mime_type: str, *, timeout_s: float = 30.0
    ) -> ReceiptExtraction:
        ok, detail = self.status()
        if not ok or not self.model_spec:
            raise ProviderError(f"Provider {self.name} is not configured: {detail}")

        prompted = self.use_prompted_output
        if prompted is None:
            lowered = self.model_spec.lower()
            prompted = ("ollama.com" in lowered) or ("-cloud" in lowered)

        agent = build_receipt_agent(self.model_spec, use_prompted_output=prompted)
        result = agent.run_sync(
            [_VISION_PROMPT, BinaryContent(data=image_bytes, media_type=mime_type)],
            usage_limits=UsageLimits(request_limit=4),
            model_settings={"timeout": timeout_s},
        )
        return result.output


class OllamaCloudProvider:
    name: str = "ollama-cloud"
    kind: Literal["local", "cloud"] = "cloud"

    def __init__(self, model: str = "deepseek-v4.1-flash") -> None:
        self.model = model

    def status(self) -> tuple[bool, str]:
        if os.getenv("OLLAMA_API_KEY"):
            return True, f"Ollama Cloud ({self.model})"
        return False, "set OLLAMA_API_KEY to enable"

    def extract(
        self, image_bytes: bytes, mime_type: str, *, timeout_s: float = 30.0
    ) -> ReceiptExtraction:
        api_key = os.getenv("OLLAMA_API_KEY")
        if not api_key:
            raise ProviderError("OLLAMA_API_KEY is not set.")

        from ollama import Client

        client = Client(
            host="https://ollama.com",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout_s,
        )
        try:
            response = client.chat(
                model=self.model,
                messages=[
                    {"role": "user", "content": _VISION_PROMPT, "images": [image_bytes]}
                ],
                format=ReceiptExtraction.model_json_schema(),
                options={"temperature": 0},
            )
        finally:
            inner = getattr(client, "_client", None)
            if inner is not None and hasattr(inner, "close"):
                inner.close()
        raw_reply = response.message.content or ""
        data = normalize_extraction_dict(_parse_json_reply(raw_reply))
        return ReceiptExtraction.model_validate(data)


class MistralOcrProvider:
    name: str = "mistral-ocr"
    kind: Literal["local", "cloud"] = "cloud"

    def __init__(self, model: str = "mistral-ocr-latest") -> None:
        self.model = model

    def status(self) -> tuple[bool, str]:
        if os.getenv("MISTRAL_API_KEY"):
            return True, f"Mistral OCR ({self.model})"
        return False, "set MISTRAL_API_KEY to enable"

    def extract(
        self, image_bytes: bytes, mime_type: str, *, timeout_s: float = 30.0
    ) -> ReceiptExtraction:
        api_key = os.getenv("MISTRAL_API_KEY")
        if not api_key:
            raise ProviderError("MISTRAL_API_KEY is not set.")

        from mistralai.client import Mistral

        b64 = base64.b64encode(image_bytes).decode("ascii")
        doc_payload = (
            {"type": "document_url", "document_url": f"data:{mime_type};base64,{b64}"}
            if mime_type == "application/pdf"
            else {"type": "image_url", "image_url": f"data:{mime_type};base64,{b64}"}
        )
        with Mistral(api_key=api_key) as client:
            response = client.ocr.process(
                model=self.model,
                document=doc_payload,
                document_annotation_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "receipt",
                        "schema": _MistralReceipt.model_json_schema(),
                        "strict": True,
                    },
                },
                timeout_ms=max(1000, int(timeout_s * 1000)),
            )
        raw_text = "\n\n".join(
            getattr(p, "markdown", "") or "" for p in (response.pages or [])
        )
        return _merge_mistral_reply(response.document_annotation, raw_text)


class ProviderRegistry:
    def __init__(
        self,
        providers: dict[str, ReceiptProvider] | None = None,
        *,
        default_provider_name: str = LOCAL_PROVIDER_NAME,
        enrichment_enabled: bool = False,
        default_timeout_s: float = 30.0,
    ) -> None:
        self.providers: dict[str, ReceiptProvider] = dict(providers or {})
        if LOCAL_PROVIDER_NAME not in self.providers:
            self.providers[LOCAL_PROVIDER_NAME] = OcriaNanoProvider()
        self.default_provider_name = default_provider_name
        self.enrichment_enabled = enrichment_enabled
        self.default_timeout_s = default_timeout_s

    @classmethod
    def from_settings(cls, settings: Settings) -> ProviderRegistry:
        providers: dict[str, ReceiptProvider] = {
            LOCAL_PROVIDER_NAME: OcriaNanoProvider(),
            "ollama-cloud": OllamaCloudProvider(model=settings.ollama_cloud_model),
            "mistral-ocr": MistralOcrProvider(model=settings.mistral_ocr_model),
            "gemini": PydanticAIVisionProvider(
                "gemini",
                settings.gemini_model,
                api_key_envs=("GEMINI_API_KEY", "GOOGLE_API_KEY"),
            ),
            "claude": PydanticAIVisionProvider(
                "claude",
                settings.claude_model,
                api_key_envs=("ANTHROPIC_API_KEY",),
            ),
            "pydantic-ai": PydanticAIVisionProvider(
                "pydantic-ai", settings.pydantic_ai_model
            ),
        }
        return cls(
            providers,
            default_provider_name=settings.provider,
            enrichment_enabled=settings.enrichment_enabled,
            default_timeout_s=settings.provider_timeout_s,
        )

    def list_statuses(self) -> list[dict[str, Any]]:
        statuses = []
        for name, prov in self.providers.items():
            configured, detail = prov.status()
            statuses.append(
                {
                    "name": name,
                    "kind": prov.kind,
                    "configured": configured,
                    "detail": detail,
                    "is_default": name == self.default_provider_name,
                }
            )
        return statuses

    def _run_with_timeout(
        self,
        provider: ReceiptProvider,
        image_bytes: bytes,
        mime_type: str,
        timeout_s: float,
    ) -> ReceiptExtraction:
        if provider.kind == "local":
            return provider.extract(image_bytes, mime_type, timeout_s=timeout_s)

        executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        future = executor.submit(
            provider.extract, image_bytes, mime_type, timeout_s=timeout_s
        )
        try:
            return future.result(timeout=timeout_s)
        except concurrent.futures.TimeoutError as exc:
            future.cancel()
            raise ProviderTimeoutError(
                f"{provider.name} timed out after {timeout_s:.1f}s"
            ) from exc
        finally:
            # Never block capture waiting on a hung cloud call.
            executor.shutdown(wait=False, cancel_futures=True)

    def extract_with_fallback(
        self,
        image_bytes: bytes,
        mime_type: str,
        *,
        requested_provider: str | None = None,
        timeout_s: float | None = None,
    ) -> ProviderRunResult:
        target = requested_provider or self.default_provider_name
        eff_timeout = timeout_s if timeout_s is not None else self.default_timeout_s
        prov = self.providers.get(target)
        plan = plan_provider_route(
            requested_provider,
            default_provider=self.default_provider_name,
            enrichment_enabled=self.enrichment_enabled,
            target_status=prov.status() if prov is not None else None,
        )

        if plan.provider_name != LOCAL_PROVIDER_NAME and prov is not None:
            try:
                ext = self._run_with_timeout(prov, image_bytes, mime_type, eff_timeout)
                return ProviderRunResult(extraction=ext, provider_used=plan.provider_name)
            except Exception as exc:
                plan = ProviderRoutePlan(
                    provider_name=LOCAL_PROVIDER_NAME,
                    fallback_from=target,
                    enrichment_error=str(exc)[:240] or exc.__class__.__name__,
                )

        local_provider = self.providers[LOCAL_PROVIDER_NAME]
        ext = local_provider.extract(image_bytes, mime_type, timeout_s=eff_timeout)
        return ProviderRunResult(
            extraction=ext,
            provider_used=LOCAL_PROVIDER_NAME,
            fallback_from=plan.fallback_from,
            enrichment_error=plan.enrichment_error,
        )

    def extract_direct(
        self,
        provider_name: str,
        image_bytes: bytes,
        mime_type: str,
        *,
        timeout_s: float | None = None,
    ) -> ReceiptExtraction:
        """Execute a single provider directly without falling back to local OCR."""
        prov = self.providers.get(provider_name)
        if prov is None:
            raise ProviderError(f"Unknown provider {provider_name!r}")
        configured, detail = prov.status()
        if not configured:
            raise ProviderError(f"{provider_name} not configured: {detail}")
        eff_timeout = timeout_s if timeout_s is not None else self.default_timeout_s
        return self._run_with_timeout(prov, image_bytes, mime_type, eff_timeout)
