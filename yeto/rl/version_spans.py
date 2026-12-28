"""Policy versions for a completion, in half-open completion-token offsets."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

WeightVersionSpans = tuple[tuple[int, int, int], ...]
AGENTIC_WEIGHT_SPANS = "agentic_weight_version_spans"


def check_version_spans(spans: WeightVersionSpans, length: int, error: type[Exception]) -> None:
    """Absent spans preserve the old scalar version convention."""
    if not spans:
        return
    offset = 0
    for span in spans:
        if (not isinstance(span, tuple) or len(span) != 3
                or any(type(x) is not int or x < 0 for x in span)):
            raise error("weight_version_spans must contain non-negative integer triples")
        start, end, _ = span
        if start != offset or end > length or (end <= start and not (length == 0 and len(spans) == 1)):
            raise error("weight_version_spans must exactly tile the completion")
        offset = end
    if offset != length:
        raise error("weight_version_spans must cover every completion token")


def generated_versions(versions: list[int | None], metadata: Mapping[str, Any] | None,
                       mask: Sequence[int] | None) -> list[int | None]:
    """Exclude tool output only for samples whose spans cover generated tokens alone.

    The per-position list itself stays aligned to the response for TIS and replay.
    """
    if (isinstance(metadata, Mapping) and metadata.get(AGENTIC_WEIGHT_SPANS) is True
            and mask is not None and len(mask) == len(versions)):
        return [v for v, m in zip(versions, mask, strict=True) if m]
    return versions
