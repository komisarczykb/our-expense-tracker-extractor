"""FastAPI application — POST /extract + GET /health.

``POST /extract`` accepts EITHER a multipart ``file`` OR an object-storage
``key`` (never both). The response is the :class:`ExtractResponse` contract, so
FastAPI's generated OpenAPI schema is the authoritative documentation for the
Java caller.
"""

from __future__ import annotations

import logging
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import ValidationError

from . import __version__
from .pipeline.ocr import OcrNotAvailableError
from .pipeline.router import UnsupportedInputError
from .pipeline.runner import run_extraction
from .schema.request import ExtractRequest
from .schema.response import ExtractResponse
from .settings import SETTINGS
from .storage.s3 import S3StorageFetcher, StorageFetcher, guess_mime

logger = logging.getLogger(__name__)


def create_app(
    settings=SETTINGS,
    *,
    storage_fetcher: StorageFetcher | None = "_default",
) -> FastAPI:
    app = FastAPI(title="Expense OCR", version=__version__)

    fetcher = _default_fetcher(settings) if storage_fetcher == "_default" else storage_fetcher

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.post("/extract", response_model=ExtractResponse)
    async def extract(
        file: Annotated[UploadFile | None, File(description="Receipt/invoice file")] = None,
        key: Annotated[str | None, Form(description="Object-storage key")] = None,
    ) -> ExtractResponse:
        data, mime = await _resolve_input(file, key, fetcher)
        try:
            return run_extraction(data, mime, settings=settings)
        except UnsupportedInputError as exc:
            raise HTTPException(status_code=415, detail=str(exc)) from exc
        except OcrNotAvailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:  # noqa: BLE001 - surface as 422 for the caller
            logger.exception("extraction failed")
            raise HTTPException(
                status_code=422, detail=f"extraction failed: {exc}"
            ) from exc

    return app


async def _resolve_input(file, key, fetcher) -> tuple[bytes, str]:
    if file is not None and key is not None:
        raise HTTPException(400, "provide either 'file' or 'key', not both")
    if file is not None:
        data = await file.read()
        mime = file.content_type or guess_mime(file.filename or "")
        return data, mime
    if key is not None:
        try:
            ExtractRequest(key=key)  # validate non-empty / length
        except ValidationError as exc:
            raise HTTPException(422, detail=exc.errors()) from exc
        if fetcher is None:
            raise HTTPException(400, "object-storage not configured (set EXTRACTOR_S3_* settings)")
        return fetcher.fetch(key)
    raise HTTPException(400, "provide a 'file' upload or a 'key'")


def _default_fetcher(settings) -> StorageFetcher | None:
    if not settings.s3_configured:
        return None
    return S3StorageFetcher(
        endpoint_url=settings.s3_endpoint_url,
        region=settings.s3_region,
        bucket=settings.s3_bucket,
        access_key=settings.s3_access_key,
        secret_key=settings.s3_secret_key,
    )


app = create_app()
