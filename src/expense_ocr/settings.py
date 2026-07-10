"""Runtime settings, loaded from environment (EXTRACTOR_* vars) / .env."""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="EXTRACTOR_", env_file=".env", extra="ignore")

    # server
    host: str = "0.0.0.0"
    port: int = 8000

    # OCR
    ocr_engine_name: str = "rapidocr"  # engine selection (swap point)
    ocr_dpi: int = 300
    # Photo inputs are upscaled when the shorter side is below this (px) so the
    # OCR text detector sees receipt text at a usable resolution.
    ocr_min_image_dim: int = 700
    ocr_upscale_factor: float = 3.0

    # object storage (S3-compatible) for the `key` input path
    s3_endpoint_url: str | None = None  # blank = AWS default; http://localhost:9000 = MinIO
    s3_region: str = "us-east-1"
    s3_bucket: str | None = None
    s3_access_key: str | None = None
    s3_secret_key: str | None = None

    @property
    def s3_configured(self) -> bool:
        return bool(self.s3_bucket and self.s3_access_key and self.s3_secret_key)


SETTINGS = Settings()
