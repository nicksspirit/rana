# 0001 — OCR and vision providers for V1

- **Status:** Proposed
- **Date:** 2026-12-16
- **Issue:** #20 (research). Informs provider wiring in #5 and the offline baseline in #1.
- **Evidence:** `notebooks/ocr_eval.py` (marimo), run on the fold3 phone.

## Decision

| Role | Provider | Why |
|---|---|---|
| Local offline baseline | **OCRia-nano-1** (LlamaIndex, via LiteParse, CPU) | Best offline option tested: 9/12 totals vs Tesseract's 5/12, holds up on messy photos (5/6 vs 1/6), ~1.5–1.8 s per receipt on a phone CPU. |
| Dev enrichment | **`deepseek-v4.1-flash` on Ollama Cloud** (replaces `qwen3-vl:235b`) | 11/12 totals, 10/12 valid item counts, ~5.6 s median (27.6 s max on long receipts), covered by the Ollama subscription. `qwen3-vl:235b` was retired on 2026-06-16. |
| Production enrichment | **Mistral OCR with document annotations** | 12/12 totals, 10/12 valid item counts, ~3.1 s median (6.9 s max), ~$5 per 1,000 receipts. |

Line items need an enrichment provider (or a smarter parser): the offline baseline reads most raw text cleanly, but the heuristic regex parser only gets 3/12 item counts right. Capture must still succeed offline (#1, #5), so the pipeline stores the baseline read and enriches when a provider is reachable.

## Evaluation

Six real receipts (two long, all clean scans) plus a synthetic messy-photo copy of each: tilt, blur, shadow, noise, JPEG compression. Ground truth (total, item-line count) was checked by eye and is in `data/sample_receipts/labels.csv`. Local backends ran on the fold3 phone (Snapdragon 888, Termux/Debian guest); cloud backends ran from the same notebook.

| Backend | Totals correct (clean / messy) | Valid item counts | Median / max latency | Cost per 1,000 |
|---|---|---|---|---|
| Mistral OCR + annotations | 12/12 (6 / 6) | 10/12 | 3.1 s / 6.9 s | ~$5 (estimate) |
| deepseek-v4.1-flash (Ollama Cloud) | 11/12 (5 / 6) | 10/12 | 5.6 s / 27.6 s | $0 marginal (subscription) |
| OCRia-nano-1 (local) | 9/12 (4 / 5) | 3/12 | 1.5 s / 2.8 s | $0 |
| Tesseract (local) | 5/12 (4 / 1) | 1/12 | 1.3 s / 2.8 s | $0 |

Failure modes seen:

- **Multi-step totals:** Plato's Closet prints "Sales Total 66.60" then "TOTAL 57.85" after store credit. Both local backends (through the heuristic parser) took 66.60; both cloud models got 57.85.
- **Long receipts:** OCRia-nano misread the 36-unit WinCo total as 195.28 (true 196.28). deepseek-v4.1-flash made the same misread on one of two runs, at temperature 0, and spiked to 27.6 s (14.9k output tokens).
- **Schema drift & raw text formatting (deepseek-v4.1-flash):** ignored the JSON schema on several runs (string prices with trailing flags like `"10.15 FS"` / `"$36.00 T"`, missing names or prices on 2 of 12 runs), and produced inconsistently formatted `raw_text` (splitting items across multiple lines, uneven column spacing, occasional bracketed prose) compared to OCRia-nano and Mistral OCR.
- **Subtle line-item errors (Mistral OCR):** missed 1 of 6 shoes (`AIR FORCE 1 LE (GS)`) on the clean Nike receipt, picked the department header (`GEN MERCHANDISE`) instead of the item name on clean Safeway, and misread one price (`12.60 → 12.80`) on messy Plato's Closet.
- **Blurry scans:** the McDonald's "$5" meal is often read as 5.30 by both cloud models, so items sum to 14.80 while the total, 14.50, is read correctly.
- **Messy photos:** Tesseract found a total on 1 of 6; the others were unaffected on totals.
- **Shorthand** (`PPR,BELL GRN`, `BRY,BLACK`): kept verbatim by every backend; no expansion was asked for or attempted.

## Rejected or deferred

- **Gemini 3 Flash & Claude Haiku:** removed from the test bench (no API keys configured; not pursuing for V1).
- **`qwen3-vl:235b` (Ollama Cloud):** retired on 2026-06-16.
- **DeepSeek-OCR (local via Ollama):** only published as a 6.69 GB bf16 model, which is more than the phone's ~4 GB of free RAM. It is not offered on Ollama Cloud.
- **GLM-OCR (local via Ollama):** 0.3 tokens/s on the phone (15+ minutes per receipt) while Home Assistant held the CPU. Removed.
- **Tesseract:** kept in the notebook as a reference only.

## Consequences

- **#1:** use OCRia-nano-1 through LiteParse (`ocr_backend="ocria-nano"`). The weights (~110 MB plus ONNX Runtime) are pulled once at install, then it runs offline.
- **#5:** providers return the shared receipt schema used by the notebook. Treat model JSON as untrusted: Ollama Cloud ignored the schema for deepseek-v4.1-flash (markdown fences, string amounts, `items` instead of `line_items`), so normalize and validate before saving (`parse_json_reply`, `normalize_extraction`, `as_number` in the notebook).
- **Mistral OCR:** use `document_annotation_format`, not plain OCR. Its markdown splits labels from amounts, so text parsing found no totals.
- **Totals check (#11):** a plain "items add up to the subtotal" rule misfires on discounts, store credit and multi-step totals (Plato's Closet, Nike). The check needs those adjustments, not just a sum.
- **Re-run before wiring #5:** the sample is small (6 receipts, real photos simulated). Add real phone photos to `data/sample_receipts/`, tag them `messy_photo` in `labels.csv`, and run the notebook again.

## Reproduce

```bash
uvx marimo edit --sandbox notebooks/ocr_eval.py
```

API keys come from the environment (`MISTRAL_API_KEY`, `OLLAMA_API_KEY`); backends without a key are skipped. Prices in the notebook's `PRICES` table were checked on 2026-12-16 and should be verified before budgeting.
