# Expense OCR

Standalone, self-hosted Python microservice that extracts **structured
line-item data** from receipts and invoices (photos and PDFs), optimized for
Polish fiscal documents (`paragon fiskalny` / `faktura`): comma decimals, PTU
VAT letters (A/B/C…), and NIP identification. Takes a file or an object-storage
key and returns normalized JSON — **no database, no auth, no paid or hosted LLM
APIs**.

A separate Java application calls `POST /extract`; FastAPI's generated OpenAPI
schema (at `/docs`) is the authoritative contract. Money is exact `Decimal`,
serialized as JSON **strings** for lossless `BigDecimal` interop on the Java
side. Stack: Python 3.12, FastAPI, uv, PyMuPDF, OpenCV, RapidOCR (ONNX), boto3.

---

## Important note

Project will be suspended/replaced by AI based content recognition,
the ratio of accuracy-2-price is so low that it will reduce the amount
of work required for fine-tuning the COR layer for each doctype by ~90% (blind shot lol).

---

## Quick start

Requires [uv](https://docs.astral.sh/uv/) and Python ≥ 3.12. `uv.lock` is
committed, so installs are reproducible.

```bash
# Core + dev tooling. The PDF text-layer route + all non-OCR tests pass here —
# the heavy OCR engine is NOT pulled in, so the app boots and stays green.
uv sync --extra dev

# Add OCR (pick ONE based on host hardware) to handle photos / scanned pages:
uv sync --extra dev --extra cpu   # onnxruntime CPU build (PP-OCR Latin/multilingual)
# uv sync --extra dev --extra gpu # onnxruntime-gpu (NVIDIA + CUDA)

uv run uvicorn expense_ocr.app:app --reload   # http://localhost:8000
```

Smoke test:

```bash
curl http://localhost:8000/health
# -> {"status":"ok"}

# multipart file upload
curl -F file=@tests/eval/fixtures/sample_01/input.pdf http://localhost:8000/extract | jq .

# OR an object-storage key (configure EXTRACTOR_S3_* first)
curl -F key=receipts/2026/01.pdf http://localhost:8000/extract | jq .
```

---

## The contract — `POST /extract`

Accepts **either** a multipart `file` **or** a form field `key` (object-storage
key) — never both. Returns the `ExtractResponse` JSON document.

| Section | Fields |
|---|---|
| _(top-level)_ | `schema_version` (`"1.0"`), `confidence` (overall 0–1) |
| `document` | `document_type` (`receipt` \| `invoice` \| `unknown`), `doc_number`, `issue_date`, `currency` (`"PLN"`), `price_basis` (`gross` \| `net` \| `unknown`) |
| `seller` | `name`, `nip` (normalized 10-digit), `address` |
| `totals` | `total`, `subtotal`, `total_net`, `total_vat`, `currency` |
| `vat_summary[]` | `rate`, `letter`, `net`, `vat`, `gross` (parsed from the PTU legend) |
| `line_items[]` | `name`, `quantity`, `unit`, `unit_price`, `line_total`, `vat_rate`, `vat_letter`, `confidence`, `bbox`, `fields_confidence`, `warnings` |
| `warnings[]` | `code`, `message`, `severity`, `location`, `detail` |
| `processing` | `route`, `engine`, `ocr_model`, `dpi`, `page_count`, `preprocessing`, `stage_timings_ms` |

**Money is `Decimal`, serialized as JSON strings** (e.g. `"12.99"`) — lossless,
trailing-zero-preserving, and trivially parsed into `BigDecimal`. The Pydantic
source of truth is [`src/expense_ocr/schema/response.py`](src/expense_ocr/schema/response.py);
an end-to-end check lives in [`tests/integration/test_extract_endpoint.py`](tests/integration/test_extract_endpoint.py).

- **VAT rates are never hardcoded.** The PTU legend is read off each receipt and
  resolves letter→rate; line items carry both the resolved `vat_rate` and the
  original `vat_letter`.
- **`price_basis`** tells the caller whether `unit_price` / line values are gross
  (Polish receipts) or net (Polish invoices).

Error mapping:

| Status | Meaning |
|---|---|
| `415` | unsupported input (neither a recognized PDF nor image) |
| `422` | unreadable file / extraction failed |
| `503` | OCR engine not installed — install the `cpu` (or `gpu`) extra |
| `400` | missing both `file` and `key`, or both provided; or `key` path used while object storage is not configured |

---

## Pipeline

Eight composable stages. The PDF text-layer route and the OCR route both
normalize to the same `Token` (text + bbox + score), so stages 5–8 run
identically regardless of where the text came from. Each stage stays independent
and unit-tested.

```
input ─► 1. Router ─► (text layer?) ─┬─ yes ─► tokens (score 1.0)
                                     └─ no  ─► 2. Rasterizer ─► 3. Preprocessor ─► 4. OCR ─► tokens
            │
            └─► 5. Layout ─► 6. Structuring ─► 7. Normalization ─► 8. Validation ─► ExtractResponse
```

1. **Router** — per-page: lift the PDF text layer (exact, no OCR) or flag the
   page for OCR. Images are always OCR; PDFs are inspected page by page so mixed
   documents (some pages born-digital, some scanned) are handled correctly.
2. **Rasterizer** — render image-only PDF pages to RGB at ~300 DPI (PyMuPDF).
3. **Preprocessor** — OpenCV crop / deskew / perspective-warp; tunable per engine.
4. **OCR** — `OcrEngine` interface; default **RapidOCR** (ONNX, PP-OCR Latin/
   multilingual, handles Polish diacritics).
5. **Layout** — cluster tokens into rows, isolate the item region, split columns
   (header-anchored, with a numeric-heuristic fallback).
6. **Structuring** — `ReceiptParser` registry keyed by seller NIP (generic
   fallback); VAT legend parsed off each receipt; extract seller/date/totals.
7. **Normalization** — comma→dot, OCR digit-confusion fixing (O→0, l→1, S→5…)
   applied to **numeric fields only**, never to free text.
8. **Validation** — arithmetic cross-checks + self-correction: derive a single
   missing value from the other two; fix single-digit misreads in `line_total`;
   failing checks flag low-confidence rows rather than dropping them.

**Swap seams** (extend the service without touching the rest of the pipeline):

- **OCR engine** — [`OcrEngine`](src/expense_ocr/pipeline/ocr.py) Protocol; lazy
  import via `get_engine(name)` so the app boots and non-OCR tests pass without
  the heavy OCR dependency installed.
- **Per-shop parsers** — [`ReceiptParser`](src/expense_ocr/parsers/base.py)
  registry keyed by NIP, with [`GenericReceiptParser`](src/expense_ocr/parsers/generic.py)
  as the fallback.
- **Object storage** — [`StorageFetcher`](src/expense_ocr/storage/s3.py) Protocol;
  default `S3StorageFetcher` works with any S3-compatible store (AWS S3, MinIO).

---

## Configuration

All settings are environment variables with the `EXTRACTOR_` prefix (loaded from
`.env`). See [`.env.example`](.env.example). Pipeline tuning knobs (router
`min_text_chars`, rasterizer DPI, validation tolerances) live in
[`src/expense_ocr/config.py`](src/expense_ocr/config.py).

| Var | Default | Purpose |
|---|---|---|
| `EXTRACTOR_HOST` / `EXTRACTOR_PORT` | `0.0.0.0` / `8000` | server bind |
| `EXTRACTOR_OCR_ENGINE_NAME` | `rapidocr` | OCR engine (swap point) |
| `EXTRACTOR_OCR_DPI` | `300` | rasterization DPI for image-only PDF pages |
| `EXTRACTOR_S3_ENDPOINT_URL` | _(blank)_ | blank = AWS defaults; `http://localhost:9000` = MinIO |
| `EXTRACTOR_S3_REGION` | `us-east-1` | S3 region |
| `EXTRACTOR_S3_BUCKET` | _(blank)_ | bucket behind the `key` input path |
| `EXTRACTOR_S3_ACCESS_KEY` / `EXTRACTOR_S3_SECRET_KEY` | _(blank)_ | S3 credentials |

The `key` path is only available when S3 is configured (bucket + access key +
secret key all set); otherwise `POST /extract` with a `key` returns `400`.

---

## Running with Docker

The [`Dockerfile`](Dockerfile) builds a CPU image by default; pass
`--build-arg EXTRAS=gpu` for NVIDIA/CUDA hosts. [`docker-compose.yml`](docker-compose.yml)
brings up the service alongside a MinIO bucket for the `key` path:

```bash
docker compose up --build     # extractor on :8000, MinIO on :9000 (console :9001)
```

---

## Evaluation

`tests/eval/` is a deterministic harness that scores extraction accuracy so
engine / DPI / preprocessing choices can be tuned objectively (no randomness).
See [`tests/eval/README.md`](tests/eval/README.md).

```bash
uv run python tests/eval/score.py                                # in-process (fastest)
uv run python tests/eval/score.py --http http://localhost:8000    # against a running server
uv run python tests/eval/score.py --private                       # also score local/private (gitignored) fixtures
```

It reports line-item precision / recall / F1, item-field accuracy
(`quantity` / `unit_price` / `line_total` / `vat_rate`), and document-field
accuracy (`seller` / `nip` / `issue_date` / `total` / `currency`). The committed
`sample_0{1,2,3}` fixtures are **born-digital synthetic PDFs** with fake,
checksum-valid NIPs — no real seller data — so the harness is green on a bare
`uv sync --extra dev` (the text-layer route handles them with no OCR installed).

---

## Development

```bash
uv sync --extra dev          # install + dev deps (OCR optional)
uv run pytest                # unit + integration tests
uv run ruff check src tests  # lint
```

The OCR engine is lazily imported: with only `--extra dev`, the app boots, the
text-layer PDF route works, and every non-OCR test passes. Image and scanned-PDF
inputs require `--extra cpu` (or `gpu`) — otherwise they return `503`.

---

## Notes & constraints

- **Latency:** extraction is a synchronous single-file POST. OCR on a 300 DPI
  multi-page invoice can take **10–60 s on CPU** — the Java client should use a
  generous HTTP timeout.
- **Self-hosted / free:** RapidOCR (ONNX) avoids the heavy PaddlePaddle
  framework; PaddleOCR remains a one-file swap behind the `OcrEngine` interface.
- **PII:** never commit real receipts (NIPs, names, addresses). Only synthetic,
  PII-free samples belong under `tests/eval/fixtures/`; real data goes in
  `tests/eval/private/` (gitignored).
