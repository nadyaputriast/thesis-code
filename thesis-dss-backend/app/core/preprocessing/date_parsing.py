"""
Single source of truth for parsing transaction dates.

Why this module exists
----------------------
Before this, `feature_extraction._default_date_parser` did the parsing, and
`data_cleaning.removed_invalid_records` only checked that the date cell was
non-empty. Consequences:

  * A row with date "31/02/2024" or "not-a-date" survived cleaning and then
    killed the whole clustering run in the middle of feature extraction,
    long after the user could do anything about it.
  * Dates were parsed TWICE per row (once per RFM and LRFM extraction),
    which dominated runtime on 100k-row files.
  * `01/02/2024` was silently assumed to be DD/MM/YYYY with no way to tell
    the user their file might be MM/DD/YYYY.

One parser, used by both cleaning (validation) and extraction (aggregation),
with an explicit, user-overridable format. No dateutil dependency.
"""

from datetime import date, datetime, timezone
from typing import Any, Dict, Iterable, Optional, Tuple

import numpy as np

# UI-facing name -> strptime format. "auto" means "try the list below".
DATE_FORMATS: Dict[str, str] = {
    "ISO8601": "%Y-%m-%d",
    "DD/MM/YYYY": "%d/%m/%Y",
    "MM/DD/YYYY": "%m/%d/%Y",
    "DD-MM-YYYY": "%d-%m-%Y",
    "YYYY/MM/DD": "%Y/%m/%d",
    "DD.MM.YYYY": "%d.%m.%Y",
}

_AUTO_FORMATS: Tuple[str, ...] = (
    "%Y-%m-%d",
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%d %H:%M:%S",
    "%d/%m/%Y",
    "%m/%d/%Y",
    "%d-%m-%Y",
    "%Y/%m/%d",
    "%d.%m.%Y",
    "%d %b %Y",
    "%b %d, %Y",
)

# Slash/dash formats whose day and month fields cannot be told apart from
# the data alone. Reported to the user as an ambiguity warning.
_AMBIGUOUS_PAIRS = (
    ("DD/MM/YYYY", "MM/DD/YYYY"),
    ("DD-MM-YYYY", "MM-DD-YYYY"),
)

_MAX_DETECTION_SAMPLES = 500


def resolve_date_format(date_format: Optional[str]) -> Optional[str]:
    """
    Translate a UI label ("DD/MM/YYYY") or a raw strptime pattern
    ("%d/%m/%Y") into a strptime pattern. `None`/""/"auto" -> None, which
    means auto-detect.
    """
    if date_format is None:
        return None

    value = str(date_format).strip()
    if not value or value.lower() == "auto":
        return None

    if value in DATE_FORMATS:
        return DATE_FORMATS[value]

    # Allow callers to pass a raw strptime pattern directly.
    if "%" in value:
        return value

    raise ValueError(
        f"Unknown date_format '{date_format}'. Use 'auto' or one of "
        f"{sorted(DATE_FORMATS)}."
    )


def _to_naive_datetime(value: datetime) -> datetime:
    """Normalize tz-aware datetimes to naive UTC.

    Mixing tz-aware and naive datetimes raises TypeError on subtraction,
    which would surface as an opaque 500 in the recency calculation.
    """
    if value.tzinfo is not None:
        return value.astimezone(timezone.utc).replace(tzinfo=None)
    return value


def parse_date(value: Any, date_format: Optional[str] = None) -> datetime:
    """
    Parse one cell into a naive `datetime`.

    Raises
    ------
    ValueError
        With a message that names the offending value and, when known, the
        expected format. Callers (cleaning) turn this into a per-row drop
        instead of aborting the whole run.
    """
    fmt = resolve_date_format(date_format)

    if isinstance(value, datetime):
        return _to_naive_datetime(value)
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day)
    if isinstance(value, np.datetime64):
        return value.astype("datetime64[s]").astype(datetime)
    if isinstance(value, np.generic):
        value = value.item()

    if not isinstance(value, str):
        raise ValueError(
            f"Unsupported date value {value!r} of type {type(value).__name__}; "
            f"expected an ISO string such as '2024-01-31'."
        )

    text = value.strip()
    if not text:
        raise ValueError("Empty date value.")

    if fmt is not None:
        try:
            return datetime.strptime(text, fmt)
        except ValueError as exc:
            raise ValueError(
                f"Value {value!r} does not match the selected date format "
                f"'{fmt}'. Pick a different format on the upload screen."
            ) from exc

    # Fast path: ISO 8601, including fractional seconds and offsets.
    try:
        return _to_naive_datetime(datetime.fromisoformat(text.replace("Z", "+00:00")))
    except ValueError:
        pass

    for candidate in _AUTO_FORMATS:
        try:
            return datetime.strptime(text, candidate)
        except ValueError:
            continue

    raise ValueError(
        f"Could not parse date value {value!r}. Supported formats include "
        f"'2024-01-31', '31/01/2024', '01/31/2024', '31-01-2024', "
        f"'2024/01/31'. If your file uses something else, select it "
        f"explicitly on the upload screen."
    )


def detect_date_format(values: Iterable[Any]) -> Dict[str, Any]:
    """
    Detect the dominant date format in a column.

    Returns
    -------
    dict with:
      format      : UI label (key of DATE_FORMATS) or None if nothing parsed
      parse_rate  : fraction of the sampled cells that parsed with it
      ambiguous   : True when both DD/MM/YYYY and MM/DD/YYYY parse every
                    sampled value (e.g. all days <= 12), so the file's true
                    convention cannot be inferred
      sample_size : number of non-empty cells actually inspected
    """
    values = list(values)
    candidates = [
        v.strip() for v in values[: _MAX_DETECTION_SAMPLES]
        if isinstance(v, str) and v.strip()
    ]
    sample_size = len(candidates)
    if sample_size == 0:
        return {"format": None, "parse_rate": 0.0, "ambiguous": False, "sample_size": 0}

    scores: Dict[str, int] = {}
    for label in DATE_FORMATS:
        fmt = DATE_FORMATS[label]
        scores[label] = sum(1 for raw in candidates if _matches(raw, fmt))

    best_label = max(scores, key=lambda label: scores[label])
    best = scores[best_label]
    best_rate = best / sample_size

    ambiguous = False
    if best > 0:
        for left, right in _AMBIGUOUS_PAIRS:
            if scores.get(left) == sample_size and scores.get(right) == sample_size:
                ambiguous = True
                # Indonesian/financial exports are overwhelmingly DD/MM;
                # keep that as the deterministic choice and tell the user.
                best_label = left
                break

    return {
        "format": best_label if best > 0 else None,
        "parse_rate": best_rate,
        "ambiguous": ambiguous,
        "sample_size": sample_size,
    }


def _matches(raw: str, fmt: str) -> bool:
    try:
        datetime.strptime(raw, fmt)
        return True
    except ValueError:
        return False
