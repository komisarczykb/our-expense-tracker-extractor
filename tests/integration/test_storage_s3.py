"""Integration test for the S3-compatible storage fetcher (moto)."""

from __future__ import annotations

import boto3
import pytest
from botocore.exceptions import ClientError
from moto import mock_aws

from expense_ocr.storage.s3 import S3StorageFetcher, guess_mime


def test_guess_mime_by_extension() -> None:
    assert guess_mime("a/b.pdf") == "application/pdf"
    assert guess_mime("x.jpeg") == "image/jpeg"
    assert guess_mime("unknown.dat") == "application/octet-stream"


@mock_aws
def test_s3_fetcher_fetches_object() -> None:
    bucket = "receipts"
    body = b"%PDF-1.4 fake"
    s3 = boto3.client("s3", region_name="us-east-1")
    s3.create_bucket(Bucket=bucket)
    s3.put_object(Bucket=bucket, Key="2026/01.pdf", Body=body)

    fetcher = S3StorageFetcher(
        endpoint_url=None, region="us-east-1", bucket=bucket,
        access_key="test", secret_key="test",
    )
    data, mime = fetcher.fetch("2026/01.pdf")
    assert data == body
    assert mime == "application/pdf"


@mock_aws
def test_s3_fetcher_missing_key_raises() -> None:
    boto3.client("s3", region_name="us-east-1").create_bucket(Bucket="test-bucket")
    fetcher = S3StorageFetcher(
        endpoint_url=None, region="us-east-1", bucket="test-bucket",
        access_key="test", secret_key="test",
    )
    with pytest.raises(ClientError):  # boto3 NoSuchKey
        fetcher.fetch("nope.pdf")
