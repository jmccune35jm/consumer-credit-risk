"""Formatting helpers shared by the Phase 6 report writers.

Every number in the written reports is read from ``economic_decisions.json``. These helpers
only format values; they never compute a statistic, and an undefined value is printed as
``n/a`` rather than as zero.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

MISSING = "n/a"


def num(value: float | None, digits: int = 4, *, signed: bool = False) -> str:
    """A fixed-decimal number; ``None`` prints as ``n/a``."""
    if value is None:
        return MISSING
    return f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"


def pct(value: float | None, digits: int = 1, *, signed: bool = False) -> str:
    """A percentage; ``None`` prints as ``n/a``."""
    if value is None:
        return MISSING
    return f"{100.0 * value:+.{digits}f}%" if signed else f"{100.0 * value:.{digits}f}%"


def est(
    record: Mapping[str, object] | None,
    digits: int = 4,
    *,
    signed: bool = False,
    scale: float = 1.0,
) -> str:
    """``estimate [low, high]`` from a bootstrap interval record."""
    if not record or record.get("estimate") is None:
        return MISSING
    parts = [record["estimate"], record["low"], record["high"]]
    first, low, high = (f"{scale * float(v):{'+' if signed else ''}.{digits}f}" for v in parts)  # type: ignore[arg-type]
    return f"{first} [{low}, {high}]"


def est_pct(record: Mapping[str, object] | None, digits: int = 1, *, signed: bool = False) -> str:
    """``estimate [low, high]`` as percentages."""
    if not record or record.get("estimate") is None:
        return MISSING
    first, low, high = (
        f"{100.0 * float(record[key]):{'+' if signed else ''}.{digits}f}%"  # type: ignore[arg-type]
        for key in ("estimate", "low", "high")
    )
    return f"{first} [{low}, {high}]"


def excludes_zero(record: Mapping[str, object] | None) -> bool:
    """Whether a bootstrap interval lies strictly on one side of zero."""
    if not record or record.get("low") is None:
        return False
    return float(record["low"]) > 0 or float(record["high"]) < 0  # type: ignore[arg-type]


def rate_cell(record: Mapping[str, object] | None, digits: int = 1) -> str:
    """A fairness rate record: ``value% [low, high]`` with a flag for the reliability status."""
    if not record:
        return MISSING
    if record.get("value") is None:
        return f"suppressed (denominator {record.get('denominator')})"
    text = (
        f"{100.0 * float(record['value']):.{digits}f}% "  # type: ignore[arg-type]
        f"[{100.0 * float(record['low']):.{digits}f}, {100.0 * float(record['high']):.{digits}f}]"  # type: ignore[arg-type]
    )
    return text + (" †" if record.get("status") == "low_precision" else "")


def diff_cell(record: Mapping[str, object] | None, digits: int = 1) -> str:
    """A difference-in-percentage-points record from the Newcombe comparison."""
    if not record or record.get("difference") is None:
        return MISSING
    text = f"{100.0 * float(record['difference']):+.{digits}f}"  # type: ignore[arg-type]
    if record.get("low") is None:
        return text
    return f"{text} [{100.0 * float(record['low']):+.{digits}f}, {100.0 * float(record['high']):+.{digits}f}]"  # type: ignore[arg-type]


def table(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    """A GitHub-flavoured markdown table."""
    head = "| " + " | ".join(headers) + " |"
    rule = "| " + " | ".join("---" for _ in headers) + " |"
    body = ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join([head, rule, *body])


def short_hash(value: str, length: int = 12) -> str:
    """The first characters of a digest, for prose; tables print full digests."""
    return value[:length]
