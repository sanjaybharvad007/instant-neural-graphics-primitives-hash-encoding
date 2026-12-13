"""Summaries over seeds. With three seeds a confidence interval would be decoration, so we report the range."""
from __future__ import annotations


def summarise(values: list[float]) -> dict:
    """Mean, minimum and maximum of a non-empty list."""
    if not values:
        raise ValueError("nothing to summarise")
    values = [float(v) for v in values]
    return {"mean": sum(values) / len(values), "min": min(values), "max": max(values), "n": len(values)}
