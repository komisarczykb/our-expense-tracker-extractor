"""Extraction pipeline: eight composable stages with clean seams.

Stages share one intermediate carrier (`Token`: text + bbox + score) so that
layout → structuring → normalization → validation run identically whether the
page came from a PDF text layer or from OCR.
"""
