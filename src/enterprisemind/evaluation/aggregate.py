"""Aggregation helpers that always report numerators, denominators and missing counts.

``None`` means missing or not applicable and is never averaged as zero.

Percentiles use the nearest-rank method: for n sorted values, the p-th percentile is the
value at 1-based rank ceil(p / 100 * n). With 30 or fewer values per mode, p95 is the
largest or second-largest observation: a descriptive small-sample statistic, not an SLA.
"""

import math
import statistics


def rate(values: list[bool | None]) -> dict:
    """Share of True among known values; None entries are counted as missing."""
    known = [value for value in values if value is not None]
    true_count = sum(1 for value in known if value)
    return {"numerator": true_count, "denominator": len(known), "missing": len(values) - len(known),
            "value": true_count / len(known) if known else None}


def mean_of(values: list[float | None]) -> dict:
    known = [value for value in values if value is not None]
    return {"count": len(known), "missing": len(values) - len(known),
            "mean": statistics.fmean(known) if known else None}


def nearest_rank_percentile(values: list[float], percentile: float) -> float:
    if not values:
        raise ValueError("Percentile of an empty list is undefined")
    ordered = sorted(values)
    rank = math.ceil(percentile / 100 * len(ordered))
    return ordered[max(rank, 1) - 1]


def distribution(values: list[float | None]) -> dict:
    """Mean, median and nearest-rank p95 over known values, with the missing count."""
    known = [value for value in values if value is not None]
    if not known:
        return {"count": 0, "missing": len(values), "mean": None, "median": None, "p95": None}
    return {"count": len(known), "missing": len(values) - len(known), "mean": statistics.fmean(known),
            "median": statistics.median(known), "p95": nearest_rank_percentile(known, 95)}


def count_by(values: list[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return dict(sorted(counts.items()))


def planned_rate(values: list[bool | None], planned: int) -> dict:
    """Success over every planned case (M8-14), with the success rate among scored cases beside it.

    ``values`` holds one entry per executed case (None = unscored). Planned cases that were never
    executed, and executed cases that were not scored, are both missing: they stay in the planned
    denominator as "not confirmed successful", which is not the same as "incorrect".
    """
    if planned < len(values):
        raise ValueError("More values than planned cases")
    known = [value for value in values if value is not None]
    true_count = sum(1 for value in known if value)
    return {"numerator": true_count, "planned": planned, "scored": len(known), "missing": planned - len(known),
            "value_planned": true_count / planned if planned else None,
            "value_scored": true_count / len(known) if known else None}
