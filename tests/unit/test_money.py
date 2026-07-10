"""Tests for utils.money — Polish-formatted decimal parsing."""

from __future__ import annotations

from decimal import Decimal

from expense_ocr.utils.money import parse_decimal, quantize_money


def test_parses_comma_decimal() -> None:
    assert parse_decimal("12,99") == Decimal("12.99")


def test_parses_thousands_with_space() -> None:
    assert parse_decimal("1 234,56") == Decimal("1234.56")


def test_parses_dot_thousands_and_comma_decimal() -> None:
    assert parse_decimal("1.234,56") == Decimal("1234.56")
    assert parse_decimal("1.234.567,89") == Decimal("1234567.89")


def test_parses_dot_decimal() -> None:
    assert parse_decimal("12.99") == Decimal("12.99")


def test_extracts_first_number_from_text() -> None:
    assert parse_decimal("cena 3,50 zl") == Decimal("3.50")


def test_returns_none_on_garbage() -> None:
    assert parse_decimal("abc") is None
    assert parse_decimal(None) is None


def test_quantize_money() -> None:
    assert quantize_money(Decimal("7")) == Decimal("7.00")
    assert quantize_money(Decimal("1.2345"), places=2) == Decimal("1.23")
