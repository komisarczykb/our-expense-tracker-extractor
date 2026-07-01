# Expense OCR

Standalone, self-hosted microservice that extracts **structured line-item data**
from receipts and invoices (photos and PDFs). Optimized for Polish fiscal
documents (`paragon fiskalny` / `faktura`): comma decimals, PTU VAT letters
(A/B/C…), and NIP identification. Takes a file and returns normalized JSON —
**no database, no auth, no paid/hosted LLM APIs**.

A separate Java application calls `POST /extract`; FastAPI's generated OpenAPI
schema (at `/docs`) is the authoritative contract.

---

## Quick start

Requires [uv](https://docs.astral.sh/uv/) and Python ≥ 3.12.

```bash
# Core + dev tools (text-layer PDF route works without OCR):
uv sync --extra dev

# Add OCR (pick one based on host hardware) to handle photos / scanned pages:
uv sync --extra dev --extra cpu   # onnxruntime CPU
# uv sync --extra dev --extra gpu # onnxruntime-gpu (NVIDIA + CUDA)

uv run uvicorn expense_ocr.app:app --reload   # http://localhost:8000
```

Smoke test:

```bash
curl http://localhost:8000/health
# -> {"status":"ok"}

# multipart upload
curl -F file=@tests/eval/fixtures/sample_01/input.pdf http://localhost:8000/extract | jq .

# OR object-storage key (configure EXTRACTOR_S3_* first)
curl -F key=receipts/2026/01.pdf http://localhost:8000/extract | jq .
```

---

## The contract — `POST /extract`

Accepts **either** a multipart `file` **or** a form field `key` (object-storage
key) — never both. Returns `ExtractResponse`:

| Section | Fields |
|---|---|
| `document` | `document_type`, `doc_number`, `issue_date`, `currency`, `price_basis` |
| `seller` | `name`, `nip`, `address` |
| `totals` | `total`, `subtotal`, `total_net`, `total_vat`, `currency` |
| `vat_summary[]` | `rate`, `letter`, `net`, `vat`, `gross` (parsed from the PTU legend) |
| `line_items[]` | `name`, `quantity`, `unit`, `unit_price`, `line_total`, `vat_rate`, `vat_letter`, `confidence`, `bbox`, `fields_confidence`, `warnings` |
| `confidence` | overall 0–1 |
| `warnings[]` | `code`, `message`, `severity`, `location`, `detail` |
| `processing` | `route`, `engine`, `dpi`, `page_count`, `preprocessing`, `stage_timings_ms` |

**Money is `Decimal`, serialized as JSON strings** (e.g. `"12.99"`) for lossless
`BigDecimal` interop on the Java side. The Pydantic source of truth is
[`src/expense_ocr/schema/response.py`](src/expense_ocr/schema/response.py).

Errors: `415` unsupported input · `422` unreadable/failed extraction · `503` OCR
engine not installed (install the `cpu`/`gpu` extra) · `400` missing/both of
file+key.

---

## Pipeline

Eight composable stages with clean seams (OCR engine and per-shop parsers are
swappable without touching the rest). Both the PDF text-layer route and the OCR
route normalize to the same `Token` (text + bbox + score), so stages 5–8 run
identically regardless of source.

```
input ─► 1. Router ─► (text layer?) ─┬─ yes ─► tokens (score 1.0)
                                     └─ no  ─► 2. Rasterizer ─► 3. Preprocessor ─► 4. OCR ─► tokens
            │
            └─► 5. Layout ─► 6. Structuring ─► 7. Normalization ─► 8. Validation ─► ExtractResponse
```

1. **Router** — per-page: lift the PDF text layer (exact, no OCR) or flag for OCR.
2. **Rasterizer** — render image-only PDF pages at ~300 DPI.
3. **Preprocessor** — OpenCV crop / deskew / perspective-warp (tunable per engine).
4. **OCR** — `OcrEngine` interface; default **RapidOCR** (ONNX, PP-OCR Polish/Latin).
5. **Layout** — cluster rows, isolate the item region, split columns.
6. **Structuring** — `ReceiptParser` registry keyed by NIP (generic fallback); VAT
   legend parsed off each receipt (never hardcoded letter→rate).
7. **Normalization** — comma→dot, OCR digit-confusion fixing on numeric fields only.
8. **Validation** — arithmetic checks + self-correction (fill a missing value from
   the other two; fix single-digit misreads); failing checks flag low-confidence rows.

**Swap seams:** `OcrEngine` ([`pipeline/ocr.py`](src/expense_ocr/pipeline/ocr.py)),
`ReceiptParser` registry ([`parsers/`](src/expense_ocr/parsers/)),
`StorageFetcher` ([`storage/s3.py`](src/expense_ocr/storage/s3.py)).

---

## Configuration

All settings are env vars (prefix `EXTRACTOR_`); see [`.env.example`](.env.example).

| Var | Default | Purpose |
|---|---|---|
| `EXTRACTOR_HOST` / `EXTRACTOR_PORT` | `0.0.0.0` / `8000` | server bind |
| `EXTRACTOR_OCR_ENGINE_NAME` | `rapidocr` | OCR engine (swap point) |
| `EXTRACTOR_OCR_DPI` | `300` | rasterization DPI |
| `EXTRACTOR_S3_ENDPOINT_URL` | _(blank)_ | MinIO URL or blank for AWS |
| `EXTRACTOR_S3_REGION` | `us-east-1` | S3 region |
| `EXTRACTOR_S3_BUCKET` | _(blank)_ | bucket for the `key` path |
| `EXTRACTOR_S3_ACCESS_KEY` / `EXTRACTOR_S3_SECRET_KEY` | _(blank)_ | S3 credentials |

---

## Evaluation

`tests/eval/` scores extraction accuracy so engine/DPI/preprocessing choices can
be tuned objectively. See [`tests/eval/README.md`](tests/eval/README.md).

```bash
uv run python tests/eval/score.py                 # in-process
uv run python tests/eval/score.py --http http://localhost:8000
```

---

## Development

```bash
uv run pytest -q          # 80+ unit + integration tests
uv run ruff check src tests
```

The pipeline is designed for incremental, stage-by-stage work; each stage has
focused unit tests and is committed separately on `feat/extraction-service`.

---

## Notes & constraints

- **Latency:** synchronous single-file POST; OCR on a 300 DPI multi-page invoice
  can take 10–60 s on CPU — the Java client should use a generous HTTP timeout.
- **Self-hosted / free:** RapidOCR (ONNX) avoids the heavy PaddlePaddle framework;
  PaddleOCR remains a one-file swap behind `OcrEngine`.
- **PII:** never commit real receipts (NIPs/names/addresses). Synthetic samples
  only under `tests/eval/fixtures/`; real data goes in `tests/eval/private/`
  (gitignored).
