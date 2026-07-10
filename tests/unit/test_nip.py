"""Tests for NIP normalization and checksum validation."""

from __future__ import annotations

from expense_ocr.utils.nip import is_valid_nip, normalize_nip

VALID = "1234563224"  # verified checksum


def test_normalize_extracts_digits_from_common_formats() -> None:
    assert normalize_nip("NIP: 123-456-32-24") == VALID
    assert normalize_nip("NIP 1234563224") == VALID
    assert normalize_nip("PL1234563224") == VALID
    assert normalize_nip("foo 123 456 32 24 bar") == VALID


def test_normalize_returns_none_when_no_ten_digit_sequence() -> None:
    assert normalize_nip("no digits here") is None
    assert normalize_nip("12345") is None  # too short
    assert normalize_nip(None) is None


def test_validity_checksum() -> None:
    assert is_valid_nip(VALID) is True
    assert is_valid_nip("1234563225") is False  # wrong check digit
    assert is_valid_nip("12345") is False
    assert is_valid_nip(None) is False
