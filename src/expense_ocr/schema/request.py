"""The extraction request contract.

``POST /extract`` accepts EITHER a multipart ``file`` OR an object-storage
``key`` — never both (enforced in ``app.py``). This model validates the ``key``
form; the file upload is handled as multipart by FastAPI and is not modelled
here (an ``UploadFile`` is not a serializable field).
"""

from __future__ import annotations

from pydantic import BaseModel, Field, model_validator


class ExtractRequest(BaseModel):
    key: str | None = Field(
        None,
        description="Object-storage key to fetch and extract (alternative to a file upload).",
    )

    @model_validator(mode="after")
    def _normalize_key(self) -> ExtractRequest:
        if self.key is not None:
            self.key = self.key.strip()
            if not self.key:
                raise ValueError("key must not be empty or whitespace")
            if len(self.key) > 1024:
                raise ValueError("key must be at most 1024 characters")
        return self
