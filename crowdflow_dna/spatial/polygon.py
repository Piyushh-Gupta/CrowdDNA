"""Normalized 2D unit-coordinate and simple-polygon validation helpers."""

from __future__ import annotations

from math import hypot
from typing import Annotated

from pydantic import Field

Unit = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
Point = tuple[Unit, Unit]


def _cross(a: Point, b: Point, c: Point) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def validate_polygon(points: list[Point]) -> None:
    """Validate that points form a simple, non-degenerate polygon in unit coordinates."""
    edges = list(zip(points, points[1:] + points[:1]))
    area = sum(a[0] * b[1] - b[0] * a[1] for a, b in edges)
    if len(edges) < 3 or abs(area) <= 0.0002:
        raise ValueError("A zone needs a nondegenerate polygon.")
    for i, (a, b) in enumerate(edges):
        if hypot(a[0] - b[0], a[1] - b[1]) < 0.008:
            raise ValueError("Zone vertices must be distinct.")
        for j, (c, d) in enumerate(edges[i + 2 :], i + 2):
            if i == 0 and j == len(edges) - 1:
                continue
            overlaps = all(
                max(min(a[k], b[k]), min(c[k], d[k])) <= min(max(a[k], b[k]), max(c[k], d[k]))
                for k in (0, 1)
            )
            if overlaps and _cross(a, b, c) * _cross(a, b, d) <= 0 and _cross(c, d, a) * _cross(c, d, b) <= 0:
                raise ValueError("Zone edges must not intersect.")
