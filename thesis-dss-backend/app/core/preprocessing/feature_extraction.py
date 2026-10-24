from typing import Any, Callable, Dict, List, Optional, Tuple
from datetime import datetime
import numpy as np
from app.core.preprocessing.date_parsing import parse_date
import warnings

# Backwards-compatible name: the old module exposed this as the default
# parser. It now delegates to the shared, format-aware parser.
_default_date_parser = parse_date

DateParser = Callable[[Any], datetime]

def _resolve_parser(date_parser: Optional[DateParser],
                    date_format: Optional[str]) -> DateParser:
    if date_parser is not None:
        return date_parser
    return lambda value: parse_date(value, date_format=date_format)

def aggregate_customer_metrics(
    records: List[Dict[str, Any]],
    customer_id_field: str,
    date_field: str,
    amount_field: str,
    date_parser: Optional[DateParser] = None,
    date_format: Optional[str] = None,
) -> Dict[Any, Dict[str, Any]]:
    """
    ONE pass over the transaction log -> per-customer first/last date,
    transaction count, and total amount.

    RFM and LRFM need exactly the same aggregates; the old code walked
    (and date-parsed) the whole file twice, once per extractor. On a
    100k-row file that was the single most expensive preprocessing step.

    Accepts either raw strings or already-parsed datetimes/floats (the
    upload/cleaning path pre-parses them).
    """
    parser = _resolve_parser(date_parser, date_format)

    agg: Dict[Any, Dict[str, Any]] = {}
    
    for row_idx, row in enumerate(records):
        cust = row.get(customer_id_field)
        
        try:
            raw_date = row[date_field]
            dt = raw_date if isinstance(raw_date, datetime) else parser(raw_date)
        except Exception as exc:  # noqa: BLE001 - re-raised with row context
            raise ValueError(
                f"Failed to parse '{date_field}' at row {row_idx} "
                f"(customer_id={cust!r}): value={row.get(date_field)!r} -- {exc}. "
                f"Cleaning should have dropped this row; if you are calling "
                f"extract_rfm/extract_lrfm directly, validate dates first."
            ) from exc

        try:
            raw_amount = row[amount_field]
            amt = float(raw_amount)
        except (TypeError, ValueError, KeyError) as exc:
            raise ValueError(
                f"Failed to convert '{amount_field}' to a number at row {row_idx} "
                f"(customer_id={cust!r}): value={row.get(amount_field)!r} -- {exc}. "
                f"This row should have been dropped by "
                f"data_cleaning.removed_invalid_records(numeric_fields=[...]) "
                f"before reaching feature extraction -- check that step ran."
            ) from exc

        entry = agg.get(cust)
        if entry is None:
            agg[cust] = {
                "first_date": dt,
                "last_date": dt,
                "count": 1,
                "total_amount": amt,
            }
            continue

        if dt < entry["first_date"]:
            entry["first_date"] = dt
        if dt > entry["last_date"]:
            entry["last_date"] = dt
        entry["count"] += 1
        entry["total_amount"] += amt
        
    return agg

def _reference_datetime(agg: Dict[Any, Dict[str, Any]],
                        reference_date: Optional[Any],
                        parser: DateParser) -> datetime:
    if reference_date is None:
        return max(entry["last_date"] for entry in agg.values())
    return reference_date if isinstance(reference_date, datetime) else parser(reference_date)


def _check_non_negative_recency(recency: np.ndarray, customer_ids: List[Any], raise_on_negative: bool) -> None:
    negative_mask = recency < 0
    if not np.any(negative_mask):
        return
    
    offending = [cid for cid, is_neg in zip(customer_ids, negative_mask) if is_neg]
    message = (
        f"{len(offending)} customer(s) have NEGATIVE Recency (reference_date "
        f"falls before their last transaction). First few: {offending[:5]}. "
        f"This usually means reference_date is wrong/stale, or date_field "
        f"parsed incorrectly for these rows. If this is genuinely intentional "
        f"(e.g. backtesting against a deliberately past reference_date), call "
        f"again with raise_on_negative_recency=False."
    )
    if raise_on_negative:
        raise ValueError(message)
    else:
        warnings.warn(message)

def build_feature_matrices(
    agg: Dict[Any, Dict[str, Any]],
    reference_date: Optional[Any] = None,
    date_parser: Optional[DateParser] = None,
    raise_on_negative_recency: bool = True,
    date_format: Optional[str] = None,
    stats: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, np.ndarray, List[Any]]:
    """
    Turn per-customer aggregates into the RFM and LRFM matrices.

    Returns (X_rfm, X_lrfm, customer_ids) with:
      X_rfm  columns: [Recency, Frequency, Monetary]
      X_lrfm columns: [Length, Recency, Frequency, Monetary]
    Both matrices are row-aligned with `customer_ids`.

    `stats`, when passed, is filled in place with the derived reference date.
    That lets the API explain Recency ("days since the last transaction *in
    this file*") without parsing the date column a second time.
    """
    if not agg:
        return (
            np.zeros((0, 3), dtype=float),
            np.zeros((0, 4), dtype=float),
            [],
        )

    parser = _resolve_parser(date_parser, date_format)
    ref_dt = _reference_datetime(agg, reference_date, parser)

    if stats is not None:
        stats["reference_date"] = ref_dt.date().isoformat()
        stats["reference_date_source"] = (
            "explicit" if reference_date is not None else "latest transaction in the file"
        )

    customer_ids = list(agg.keys())
    X_rfm = np.zeros((len(customer_ids), 3), dtype=float)
    X_lrfm = np.zeros((len(customer_ids), 4), dtype=float)

    for i, cust in enumerate(customer_ids):
        entry = agg[cust]
        recency = (ref_dt - entry["last_date"]).days
        frequency = entry["count"]
        monetary = entry["total_amount"]
        length = (entry["last_date"] - entry["first_date"]).days

        X_rfm[i, 0] = recency
        X_rfm[i, 1] = frequency
        X_rfm[i, 2] = monetary

        X_lrfm[i, 0] = length
        X_lrfm[i, 1] = recency
        X_lrfm[i, 2] = frequency
        X_lrfm[i, 3] = monetary

    _check_non_negative_recency(X_rfm[:, 0], customer_ids, raise_on_negative_recency)
    return X_rfm, X_lrfm, customer_ids


def extract_rfm_lrfm(
    records: List[Dict[str, Any]],
    customer_id_field: str,
    date_field: str,
    amount_field: str,
    reference_date: Optional[Any] = None,
    date_parser: Optional[DateParser] = None,
    raise_on_negative_recency: bool = True,
    date_format: Optional[str] = None,
    stats: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, np.ndarray, List[Any]]:
    """Single-pass RFM + LRFM extraction. Preferred over calling both extractors."""
    agg = aggregate_customer_metrics(
        records,
        customer_id_field,
        date_field,
        amount_field,
        date_parser=date_parser,
        date_format=date_format,
    )
    return build_feature_matrices(
        agg,
        reference_date=reference_date,
        date_parser=date_parser,
        raise_on_negative_recency=raise_on_negative_recency,
        date_format=date_format,
        stats=stats,
    )


def extract_rfm(records: List[Dict[str, Any]],
                customer_id_field: str,
                date_field: str,
                amount_field: str,
                reference_date: Optional[Any] = None,
                date_parser: Optional[DateParser] = None,
                raise_on_negative_recency: bool = True,
                date_format: Optional[str] = None,
                ) -> Tuple[np.ndarray, List[Any]]:
    X_rfm, _, customer_ids = extract_rfm_lrfm(
        records,
        customer_id_field,
        date_field,
        amount_field,
        reference_date=reference_date,
        date_parser=date_parser,
        raise_on_negative_recency=raise_on_negative_recency,
        date_format=date_format,
    )
    return X_rfm, customer_ids

def extract_lrfm(records: List[Dict[str, Any]],
                 customer_id_field: str,
                 date_field: str,
                 amount_field: str,
                 reference_date: Optional[Any] = None,
                 date_parser: Optional[DateParser] = None,
                 raise_on_negative_recency: bool = True,
                 date_format: Optional[str] = None,
                 ) -> Tuple[np.ndarray, List[Any]]:
    _, X_lrfm, customer_ids = extract_rfm_lrfm(
        records,
        customer_id_field,
        date_field,
        amount_field,
        reference_date=reference_date,
        date_parser=date_parser,
        raise_on_negative_recency=raise_on_negative_recency,
        date_format=date_format,
    )
    return X_lrfm, customer_ids