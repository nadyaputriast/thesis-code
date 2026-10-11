from typing import List, Dict, Any, Optional, Callable, Tuple
from datetime import datetime, date
import numpy as np
import warnings

def _default_date_parser(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day)
    if isinstance(value, str):
        s = value.strip()
        for fmt in ("%Y-%m-%d", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S",
                    "%d/%m/%Y", "%m/%d/%Y"):
            try:
                return datetime.strptime(s, fmt)
            except ValueError:
                continue
        raise ValueError(f"Could not parse date value: {value!r}")
    raise TypeError(f"Unsupported date value type: {type(value)}")

def _aggregate_per_customer(records: List[Dict[str, Any]],
                            customer_id_field:str,
                            date_field: str,
                            amount_field: str,
                            date_parser: Callable[[Any], datetime]
                            ) -> Dict[Any, Dict[str, Any]]:
    agg: Dict[Any, Dict[str, Any]] = {}
    
    for row_idx, row in enumerate(records):
        cust = row.get(customer_id_field)
        
        try:
            dt = date_parser(row[date_field])
        except Exception as e:
            raise ValueError(
                f"Failed to parse '{date_field}' at row {row_idx} "
                f"(customer_id={cust!r}): value={row.get(date_field)!r} -- {e}. "
                f"If your dataset uses a date format not covered by the default "
                f"parser, pass your own `date_parser` callable into "
                f"extract_rfm/extract_lrfm."
            ) from e
        
        try:
            amt = float(row[amount_field])
        except (TypeError, ValueError, KeyError) as e:
            raise ValueError(
                f"Failed to convert '{amount_field}' to a number at row {row_idx} "
                f"(customer_id={cust!r}): value={row.get(amount_field)!r} -- {e}. "
                f"This row should have been dropped by "
                f"data_cleaning.remove_invalid_records(numeric_fields=[...]) "
                f"before reaching feature extraction -- check that step ran."
            ) from e
        
        if cust not in agg:
            agg[cust] = {
                "first_date": dt,
                "last_date": dt,
                "count": 0,
                "total_amount": 0.0,
            }
        
        entry = agg[cust]
        if dt < entry["first_date"]:
            entry["first_date"] = dt
        if dt > entry["last_date"]:
            entry["last_date"] = dt
        entry["count"] += 1
        entry["total_amount"] += amt
        
    return agg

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
        
def extract_rfm(records: List[Dict[str, Any]],
                customer_id_field: str,
                date_field: str,
                amount_field: str,
                reference_date: Optional[Any] = None,
                date_parser: Optional[Callable[[Any], datetime]] = None,
                raise_on_negative_recency: bool = True,
                ) -> Tuple[np.ndarray, List[Any]]:
    parser = date_parser or _default_date_parser
    agg = _aggregate_per_customer(records, customer_id_field, date_field, amount_field, parser)
    
    if not agg:
        return np.zeros((0, 3), dtype=float), []
    
    if reference_date is None:
        ref_dt = max(entry["last_date"] for entry in agg.values())
    else:
        ref_dt = parser(reference_date)
        
    customer_ids = list(agg.keys())
    X = np.zeros((len(customer_ids), 3), dtype=float)
    for i, cust in enumerate(customer_ids):
        entry = agg[cust]
        recency = (ref_dt - entry["last_date"]).days
        frequency = entry["count"]
        monetary = entry["total_amount"]
        X[i, 0] = recency
        X[i, 1] = frequency
        X[i, 2] = monetary
    
    _check_non_negative_recency(X[:, 0], customer_ids, raise_on_negative_recency)
    return X, customer_ids

def extract_lrfm(records: List[Dict[str, Any]],
                 customer_id_field: str,
                 date_field: str,
                 amount_field: str,
                 reference_date: Optional[Any] = None,
                 date_parser: Optional[Callable[[Any], datetime]] = None,
                 raise_on_negative_recency: bool = True,
                ) -> Tuple[np.ndarray, List[Any]]:
    parser = date_parser or _default_date_parser
    agg = _aggregate_per_customer(records, customer_id_field, date_field, amount_field, parser)
    
    if not agg:
        return np.zeros((0, 4), dtype=float), []
    
    if reference_date is None:
        ref_dt = max(entry["last_date"] for entry in agg.values())
    else:
        ref_dt = parser(reference_date)
    
    customer_ids = list(agg.keys())
    X = np.zeros((len(customer_ids), 4), dtype=float)
    for i, cust in enumerate(customer_ids):
        entry = agg[cust]
        length = (entry["last_date"] - entry["first_date"]).days
        recency = (ref_dt - entry["last_date"]).days
        frequency = entry["count"]
        monetary = entry["total_amount"]
        X[i, 0] = length
        X[i, 1] = recency
        X[i, 2] = frequency
        X[i, 3] = monetary
        
    _check_non_negative_recency(X[:, 1], customer_ids, raise_on_negative_recency)
    return X, customer_ids