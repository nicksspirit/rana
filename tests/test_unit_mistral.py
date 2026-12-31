from __future__ import annotations

import json

from rana.integrity import evaluate_totals_mismatch
from rana.parser import parse_receipt_text
from rana.providers import _merge_mistral_reply, _MistralReceipt

MARKDOWN = """CAM Asia Supermarket
| 1 Onion Salt | $2.19 |
| --- | --- |
| 葱盐 #03384400730 | |
| 1 Soy Sauce-Less Salt | $2.69 |
| SubTotal | $4.88 |
| Total | $4.88 |
"""


def test_parser_reads_markdown_table_rows() -> None:
    # Act
    extraction = parse_receipt_text(MARKDOWN)

    # Assert
    assert [(i.name, i.price) for i in extraction.line_items] == [
        ("Onion Salt", 2.19),
        ("Soy Sauce-Less Salt", 2.69),
    ]
    assert extraction.total == 4.88


def test_mistral_annotation_without_items_uses_markdown_items() -> None:
    # Arrange
    annotation = json.dumps({"merchant": "CAM Asia Supermarket", "total": 4.88})

    # Act
    extraction = _merge_mistral_reply(annotation, MARKDOWN)

    # Assert
    assert [i.price for i in extraction.line_items] == [2.19, 2.69]


def test_mistral_schema_requires_line_items() -> None:
    assert "line_items" in _MistralReceipt.model_json_schema()["required"]


def test_total_without_priced_items_is_a_mismatch() -> None:
    # Act
    result = evaluate_totals_mismatch([], 4.88, 0.0, None, 4.88)

    # Assert
    assert result.mismatch is True


def test_unit_price_is_multiplied_when_that_makes_the_receipt_add_up() -> None:
    annotation = json.dumps(
        {
            "total": 111.0,
            "line_items": [
                {"name": "Water", "price": 43.0, "quantity": 2},
                {"name": "Rice", "price": 25.0, "quantity": 1},
            ],
        }
    )

    extraction = _merge_mistral_reply(annotation, "")

    assert [i.price for i in extraction.line_items] == [86.0, 25.0]


def test_tax_already_inside_item_prices_is_not_added_twice() -> None:
    items = [{"price": 86.0}, {"price": 931.0}]

    result = evaluate_totals_mismatch(items, 834.29, 182.71, 0.0, 1017.0)

    assert result.mismatch is False
