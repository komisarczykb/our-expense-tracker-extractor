# Expense OCR

Standalone, self-hosted microservice that extracts **structured line-item data**
from receipts and invoices (photos and PDFs). Optimized for Polish fiscal
documents (`paragon fiskalny` / `faktura`): comma decimals, PTU VAT letters,
NIP identification. Takes a file, returns normalized JSON — no database, no auth.

A separate Java application calls `POST /extract`.

> **Status:** scaffold. Implementation proceeds stage-by-stage on
> `feat/extraction-service`; full setup/usage docs land once the pipeline is wired.
