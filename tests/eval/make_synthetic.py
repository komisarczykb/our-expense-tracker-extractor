"""Generate synthetic, PII-free receipt samples for the evaluation harness.

Each sample is a born-digital PDF (text layer) plus a hand-labeled ``expected.json``.
Synthetic samples are PDFs rather than images so the harness runs green *without*
the OCR extra installed — they exercise the full post-OCR pipeline (layout,
structuring, normalization, validation). Real image samples (PNG/JPG) are equally
supported by ``/extract``; they simply require the ``cpu``/``gpu`` extra.

Run:  uv run python tests/eval/make_synthetic.py
"""

from __future__ import annotations

import json
from pathlib import Path

import fitz

FIXTURES = Path(__file__).parent / "fixtures"

# Column x-positions (points) shared across samples.
COLUMNS = [("Nazwa", 40), ("Ilosc", 200), ("Cena", 280), ("Wartosc", 360), ("PTU", 450)]
LEGEND_COLUMNS = [("PTU", 40), ("Stawka", 120), ("Netto", 230), ("VAT", 330), ("Brutto", 430)]

# NIP 1234563224 and 5260250274 are checksum-valid but synthetic (not real entities).
SAMPLES = [
    {
        "id": "sample_01",
        "seller": {"name": "Sklep Testowy", "nip": "1234563224"},
        "issue_date_raw": "01.07.2026",
        "issue_date": "2026-07-01",
        "total": "11.20",
        "items": [
            {"name": "Mleko", "quantity": "2", "unit_price": "3.50", "line_total": "7.00", "letter": "A"},
            {"name": "Chleb", "quantity": "1", "unit_price": "4.20", "line_total": "4.20", "letter": "A"},
        ],
        "legend": {"A": {"rate": "23", "net": "9.11", "vat": "2.09", "gross": "11.20"}},
    },
    {
        "id": "sample_02",
        "seller": {"name": "Mini Market", "nip": "5260250274"},
        "issue_date_raw": "15.06.2026",
        "issue_date": "2026-06-15",
        "total": "13.00",
        "items": [
            {"name": "Mleko", "quantity": "2", "unit_price": "3.50", "line_total": "7.00", "letter": "A"},
            {"name": "Maslo", "quantity": "1", "unit_price": "6.00", "line_total": "6.00", "letter": "B"},
        ],
        "legend": {
            "A": {"rate": "23", "net": "5.69", "vat": "1.31", "gross": "7.00"},
            "B": {"rate": "8", "net": "5.56", "vat": "0.44", "gross": "6.00"},
        },
    },
    {
        "id": "sample_03",
        "seller": {"name": "Owocowo", "nip": "1234563224"},
        "issue_date_raw": "03.07.2026",
        "issue_date": "2026-07-03",
        "total": "7.50",
        "items": [
            {"name": "Jablka", "quantity": "0.500", "unit_price": "4.00", "line_total": "2.00", "letter": "A"},
            {"name": "Banany", "quantity": "1", "unit_price": "5.50", "line_total": "5.50", "letter": "A"},
        ],
        "legend": {"A": {"rate": "23", "net": "6.10", "vat": "1.40", "gross": "7.50"}},
    },
]


def _pl(value: str) -> str:
    """Render a dot-formatted number in Polish comma notation for the PDF."""
    return value.replace(".", ",")


def build_pdf(spec: dict) -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    y = 60
    page.insert_text((40, y), spec["seller"]["name"], fontsize=10)
    y += 20
    page.insert_text((40, y), f"NIP {spec['seller']['nip']}", fontsize=10)
    y += 20
    page.insert_text((40, y), spec["issue_date_raw"], fontsize=10)
    y += 30
    for txt, x in COLUMNS:
        page.insert_text((x, y), txt, fontsize=10)
    y += 25
    for it in spec["items"]:
        cells = [
            (it["name"], 40), (_pl(it["quantity"]), 205), (_pl(it["unit_price"]), 280),
            (_pl(it["line_total"]), 360), (it["letter"], 455),
        ]
        for txt, x in cells:
            page.insert_text((x, y), txt, fontsize=10)
        y += 25
    page.insert_text((360, y), "SUMA", fontsize=10)
    page.insert_text((430, y), _pl(spec["total"]), fontsize=10)
    y += 30
    for txt, x in LEGEND_COLUMNS:
        page.insert_text((x, y), txt, fontsize=10)
    y += 18
    for letter, entry in spec["legend"].items():
        cells = [
            (letter, 40), (entry["rate"] + "%", 120), (_pl(entry["net"]), 230),
            (_pl(entry["vat"]), 330), (_pl(entry["gross"]), 430),
        ]
        for txt, x in cells:
            page.insert_text((x, y), txt, fontsize=10)
        y += 18
    return doc.tobytes()


def build_expected(spec: dict) -> dict:
    rate_by_letter = {letter: e["rate"] for letter, e in spec["legend"].items()}
    return {
        "seller": {"name": spec["seller"]["name"], "nip": spec["seller"]["nip"]},
        "issue_date": spec["issue_date"],
        "total": spec["total"],
        "currency": "PLN",
        "line_items": [
            {
                "name": it["name"],
                "quantity": it["quantity"],
                "unit_price": it["unit_price"],
                "line_total": it["line_total"],
                "vat_rate": rate_by_letter.get(it["letter"]),
            }
            for it in spec["items"]
        ],
    }


def main() -> None:
    FIXTURES.mkdir(parents=True, exist_ok=True)
    for spec in SAMPLES:
        out = FIXTURES / spec["id"]
        out.mkdir(parents=True, exist_ok=True)
        (out / "input.pdf").write_bytes(build_pdf(spec))
        (out / "expected.json").write_text(json.dumps(build_expected(spec), indent=2, ensure_ascii=False))
        print(f"wrote {out/'input.pdf'} and {out/'expected.json'}")


if __name__ == "__main__":
    main()
