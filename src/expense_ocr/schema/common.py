"""Shared Pydantic building blocks for the API contract.

These mirror the internal pipeline carriers (``expense_ocr.pipeline.types``) but
live in the schema layer so the wire contract is decoupled from the pipeline's
dataclasses. The Java caller programs against :mod:`expense_ocr.schema.response`.
"""

from __future__ import annotations

from pydantic import BaseModel, field_validator


class BBox(BaseModel):
    """Four ``[x, y]`` corner points in page-pixel coordinates."""

    points: list[list[float]]

    @field_validator("points")
    @classmethod
    def _check_points(cls, v: list[list[float]]) -> list[list[float]]:
        if len(v) != 4:
            raise ValueError("BBox must have exactly 4 points")
        for pt in v:
            if len(pt) != 2:
                raise ValueError("each point must be [x, y]")
        return v
