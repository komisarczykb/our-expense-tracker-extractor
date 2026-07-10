"""Entry point: `python -m expense_ocr` starts the uvicorn server."""

from __future__ import annotations

import uvicorn

from .settings import SETTINGS


def main() -> None:
    uvicorn.run("expense_ocr.app:app", host=SETTINGS.host, port=SETTINGS.port)


if __name__ == "__main__":
    main()
