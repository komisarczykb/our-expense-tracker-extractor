"""Evaluation harness — score extraction accuracy against labeled samples.

For each fixture under ``tests/eval/fixtures/<id>/`` (an ``input.*`` file plus an
``expected.json``), run the extraction pipeline and score:

- **Line-item precision / recall / F1**: match predicted items to expected items
  by normalized name (preferring the closest line_total on duplicate names).
- **Item-field accuracy**: among matched items, the fraction of
  quantity/unit_price/line_total/vat_rate fields correct (amounts within tolerance).
- **Document-field accuracy**: seller_name, seller_nip, issue_date, total, currency.

Results print as a table and are written to ``tests/eval/reports/report.json``.

Usage:
    uv run python tests/eval/score.py                 # direct (in-process)
    uv run python tests/eval/score.py --http http://localhost:8000   # against a running server
    uv run python tests/eval/score.py --private       # also score gitignored local samples
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path

try:
    import httpx
except ImportError:  # pragma: no cover
    httpx = None

EVAL_DIR = Path(__file__).parent
FIXTURES = EVAL_DIR / "fixtures"
PRIVATE = EVAL_DIR / "private"  # gitignored: real/local samples (PII) scored via --private
REPORTS = EVAL_DIR / "reports"
AMOUNT_TOL = Decimal("0.01")
ITEM_FIELDS = ("quantity", "unit_price", "line_total", "vat_rate")
DOC_FIELDS = ("seller_name", "seller_nip", "issue_date", "total", "currency")


@dataclass
class SampleScore:
    sample: str
    error: str | None = None
    item_precision: float = 0.0
    item_recall: float = 0.0
    item_f1: float = 0.0
    item_field_accuracy: float = 0.0
    doc_field_accuracy: float = 0.0
    expected_items: int = 0
    predicted_items: int = 0


@dataclass
class Report:
    samples: list[SampleScore] = field(default_factory=list)

    @property
    def macro(self) -> dict:
        ok = [s for s in self.samples if not s.error]
        if not ok:
            return {}
        keys = ("item_precision", "item_recall", "item_f1", "item_field_accuracy", "doc_field_accuracy")
        return {k: round(sum(getattr(s, k) for s in ok) / len(ok), 4) for k in keys}


def discover_fixtures(private: bool = False) -> list[Path]:
    """Sorted fixture dirs. With ``private``, also include ``private/`` dirs.

    ``private/`` is gitignored (real receipt photos with PII); a missing
    ``private/`` (e.g. in CI) is silently skipped.
    """
    dirs = sorted(d for d in FIXTURES.iterdir() if d.is_dir())
    if private and PRIVATE.is_dir():
        dirs += sorted(d for d in PRIVATE.iterdir() if d.is_dir())
    return dirs


def _norm_name(name) -> str:
    return " ".join(str(name or "").lower().split())


def _to_decimal(value) -> Decimal | None:
    try:
        return Decimal(str(value).replace(",", "."))
    except (InvalidOperation, ValueError):
        return None


def _amount_eq(a, b) -> bool:
    da, db = _to_decimal(a), _to_decimal(b)
    return da is not None and db is not None and abs(da - db) <= AMOUNT_TOL


def _qty_eq(pred, exp) -> bool:
    """Quantity match (amount tolerance) — a tiebreaker for amount matching."""
    return _amount_eq(pred.get("quantity"), exp.get("quantity"))


def _str_eq(a, b) -> bool:
    return str(a or "").strip() == str(b or "").strip()


def _match_items(
    exp_items: list[dict], pred_items: list[dict]
) -> tuple[list[tuple[dict, dict | None]], list[bool]]:
    """Greedy bipartite match of expected to predicted line items.

    Two passes so matching survives OCR name-garbling on photos while staying
    identical to name-only matching for born-digital samples:

    1. Match by normalized name (preferring the closest ``line_total`` when
       several predictions share a name).
    2. For each still-unmatched expected item, rescue it by ``line_total``
       amount (± ``AMOUNT_TOL``); if several candidates match the amount,
       prefer the one whose ``quantity`` also matches.

    Returns ``(matches, used)`` where ``matches`` has one ``(expected,
    predicted|None)`` entry per expected item (order preserved) and ``used``
    flags which predicted indices were claimed (unclaimed ones are false
    positives).
    """
    used = [False] * len(pred_items)
    matches: list[tuple[dict, dict | None]] = []
    # Pass 1 — normalized name (closest line_total on duplicate names).
    for e in exp_items:
        best = -1
        for i, p in enumerate(pred_items):
            if used[i] or _norm_name(p.get("name")) != _norm_name(e.get("name")):
                continue
            if best < 0 or _total_dist(p, e) < _total_dist(pred_items[best], e):
                best = i
        if best >= 0:
            used[best] = True
            matches.append((e, pred_items[best]))
        else:
            matches.append((e, None))
    # Pass 2 — amount rescue for OCR-garbled names; prefer a quantity match.
    for mi, (e, p) in enumerate(matches):
        if p is not None:
            continue
        best = -1
        for i, pred in enumerate(pred_items):
            if used[i] or not _amount_eq(pred.get("line_total"), e.get("line_total")):
                continue
            if best < 0 or (_qty_eq(pred, e) and not _qty_eq(pred_items[best], e)):
                best = i
        if best >= 0:
            used[best] = True
            matches[mi] = (e, pred_items[best])
    return matches, used


def score_sample(sample_dir: Path, *, http_base: str | None) -> SampleScore:
    sid = sample_dir.name
    inputs = [p for p in sample_dir.iterdir() if p.name.startswith("input") and p.suffix]
    if not inputs:
        return SampleScore(sample=sid, error="no input.* file")
    inp = inputs[0]
    expected = json.loads((sample_dir / "expected.json").read_text())

    try:
        resp = _extract(inp, http_base)
    except Exception as exc:  # noqa: BLE001 - report any failure as a scored zero
        return SampleScore(sample=sid, error=f"{type(exc).__name__}: {exc}")

    score = SampleScore(sample=sid)
    exp_items = expected.get("line_items", [])
    pred_items = resp.get("line_items", [])
    score.expected_items = len(exp_items)
    score.predicted_items = len(pred_items)

    matches, used = _match_items(exp_items, pred_items)

    tp = sum(1 for _, p in matches if p is not None)
    fn = sum(1 for _, p in matches if p is None)
    fp = sum(1 for i, u in enumerate(used) if not u)
    score.item_precision = tp / (tp + fp) if (tp + fp) else 1.0
    score.item_recall = tp / (tp + fn) if (tp + fn) else 1.0
    score.item_f1 = (
        2 * score.item_precision * score.item_recall / (score.item_precision + score.item_recall)
        if (score.item_precision + score.item_recall)
        else 0.0
    )

    # Item-field accuracy on matched pairs.
    field_hits = field_total = 0
    for e, p in matches:
        if p is None:
            continue
        for f in ITEM_FIELDS:
            field_total += 1
            ev, pv = e.get(f), p.get(f)
            if f == "vat_rate":
                field_hits += _str_eq(ev, pv)
            else:
                field_hits += _amount_eq(ev, pv)
    score.item_field_accuracy = field_hits / field_total if field_total else 0.0

    # Document-field accuracy.
    doc_hits = 0
    seller = resp.get("seller", {})
    doc = resp.get("document", {})
    totals = resp.get("totals", {})
    pairs = {
        "seller_name": (seller.get("name"), expected.get("seller", {}).get("name")),
        "seller_nip": (seller.get("nip"), expected.get("seller", {}).get("nip")),
        "issue_date": (doc.get("issue_date"), expected.get("issue_date")),
        "total": (totals.get("total"), expected.get("total")),
        "currency": (doc.get("currency"), expected.get("currency", "PLN")),
    }
    for k, (got, exp) in pairs.items():
        doc_hits += _amount_eq(got, exp) if k == "total" else _str_eq(got, exp)
    score.doc_field_accuracy = doc_hits / len(DOC_FIELDS)

    return score


def _total_dist(pred, exp) -> Decimal:
    d = _to_decimal(pred.get("line_total"))
    e = _to_decimal(exp.get("line_total"))
    if d is None or e is None:
        return Decimal("Infinity")
    return abs(d - e)


def _extract(inp: Path, http_base: str | None) -> dict:
    mime = {
        ".pdf": "application/pdf", ".png": "image/png", ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg", ".tif": "image/tiff", ".tiff": "image/tiff", ".webp": "image/webp",
    }.get(inp.suffix.lower(), "application/octet-stream")
    data = inp.read_bytes()
    if http_base:
        if httpx is None:
            raise RuntimeError("httpx required for --http")
        r = httpx.post(f"{http_base}/extract", files={"file": (inp.name, data, mime)}, timeout=120)
        r.raise_for_status()
        return r.json()
    from expense_ocr.pipeline.runner import run_extraction  # local import keeps --http lightweight

    resp = run_extraction(data, mime)
    return json.loads(resp.model_dump_json())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score extraction accuracy.")
    parser.add_argument("--http", metavar="URL", help="score against a running server at URL")
    parser.add_argument(
        "--private",
        action="store_true",
        help="also score local/private samples under tests/eval/private/ (gitignored)",
    )
    args = parser.parse_args(argv)

    report = Report()
    for sample_dir in discover_fixtures(args.private):
        report.samples.append(score_sample(sample_dir, http_base=args.http))

    _print_table(report)
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "report.json").write_text(
        json.dumps({"samples": [asdict(s) for s in report.samples], "macro": report.macro}, indent=2)
    )
    print(f"\nreport written to {REPORTS / 'report.json'}")
    return 0


def _print_table(report: Report) -> None:
    header = f"{'sample':<12} {'P':>6} {'R':>6} {'F1':>6} {'fields':>7} {'doc':>6} {'items':>10} {'error':<20}"
    print(header)
    print("-" * len(header))
    for s in report.samples:
        if s.error:
            print(f"{s.sample:<12} {'-':>6} {'-':>6} {'-':>6} {'-':>7} {'-':>6} {'-':>10} {s.error:<20}")
        else:
            print(
                f"{s.sample:<12} {s.item_precision:>6.2f} {s.item_recall:>6.2f} {s.item_f1:>6.2f} "
                f"{s.item_field_accuracy:>7.2f} {s.doc_field_accuracy:>6.2f} "
                f"{s.predicted_items}/{s.expected_items:>4} "
            )
    if report.macro:
        m = report.macro
        print("-" * len(header))
        print(
            f"{'MACRO':<12} {m['item_precision']:>6.2f} {m['item_recall']:>6.2f} {m['item_f1']:>6.2f} "
            f"{m['item_field_accuracy']:>7.2f} {m['doc_field_accuracy']:>6.2f}"
        )


if __name__ == "__main__":
    sys.exit(main())
