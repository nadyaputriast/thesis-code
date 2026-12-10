import math
from datetime import datetime
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
from app.core.preprocessing.date_parsing import parse_date

def _compute_skewness(values: np.ndarray) -> float:
    """
    Compute Pearson's moment coefficient of skewness:
        g1 = mean((x - mean)^3) / std^3
    Interpretation (Bulmer 1979, Hair et al. 2019):
        |g1| < 0.5 : approximately symmetric
        0.5 <= |g1| < 1.0 : moderately skewed
        |g1| >= 1.0 : highly skewed
    """
    values = np.asarray(values, dtype=float)
    n = values.size
    if n < 2:
        return 0.0

    mean = values.mean()
    deviations = values - mean
    variance = np.mean(deviations ** 2)
    std = np.sqrt(variance)

    if std < 1e-12:
        return 0.0

    return float(np.mean(deviations ** 3) / (std ** 3))

# Duplicated removal
def _hashable(value: Any) -> Any:
    if isinstance(value, float) and value != value:
        return None  # canonical representation of NaN
    try:
        hash(value)
        return value
    except TypeError:
        return repr(value)
    
def _is_missing(value: Any) -> bool:
    """True for values that carry no information.

    Covers None, empty/whitespace-only strings, and float NaN. Note that
    `float('nan')` is NOT equal to itself, so the old `in (None, "")`
    check let NaN amounts through to feature extraction, where they
    poisoned every centroid. Also, "   " is not an empty string, so a
    cells-full-of-spaces column used to be treated as valid.
    """
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    if isinstance(value, str):
        return not value.strip()
    try:
        # Catches pandas NaT / numpy datetime64('NaT') as well, without
        # taking a pandas dependency in this module.
        if value != value:  # noqa: PLR0124 - NaN/NaT self-inequality
            return True
    except (TypeError, ValueError):
        pass
    return False

def remove_duplicates(records: List[Dict[str, Any]],
                      key_fields: Optional[List[str]]) -> Tuple[List[Dict[str, Any]], int]:
    """
    Drop duplicate rows, keeping the first occurrence.

    When `key_fields` is provided (e.g. ["Transaction ID"]), rows whose key
    is missing fall back to a full-row comparison instead of being
    collapsed together. The old implementation keyed every null
    transaction_id as `(None,)`, so 60k rows with no transaction ID became
    ONE row. That is silent, catastrophic data loss.
    """
    seen = set()
    deduped = []
    for row in records:
        if key_fields is not None:
            key_values = tuple(_hashable(row.get(f)) for f in key_fields)
            if any(_is_missing(row.get(f)) for f in key_fields):
                key = ("__missing_key__",) + tuple(
                    sorted(
                        ((str(k), _hashable(v)) for k, v in row.items()),
                        key=lambda kv: kv[0],
                    )
                )
            else:
                key = key_values
        else:
            key = tuple(sorted(
                ((str(k), _hashable(v)) for k, v in row.items()),
                key=lambda kv: kv[0],
            ))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(row)
    return deduped, len(records) - len(deduped)

_VALUE_COUNT_LIMIT = 20
# Public: the upload service labels blank transaction types with the same
# string, so the counts in the mapping screen and in the pipeline report agree.
BLANK_LABEL = "(kosong)"
_BLANK_LABEL = BLANK_LABEL

INCLUDE = "include"
EXCLUDE = "exclude"
TRANSACTION_FILTER_MODES = (INCLUDE, EXCLUDE)


def filter_transaction_types(records: List[Dict[str, Any]],
                             field: str,
                             values: List[str],
                             mode: str = INCLUDE
                             ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Row selection on the transaction-type column, before any cleaning.

    mode="include" (thesis behaviour) keeps ONLY rows whose value is in
    `values`, equivalent to the notebook's
        df_raw[df_raw["Transaction Type"].eq("Purchase")]

    mode="exclude" keeps everything EXCEPT rows whose value is in `values`,
    which is the "process all of it, but drop these" option the user asked
    for (e.g. analyse every type except Refund and Withdrawal).

    Either way it must run BEFORE deduplication and validation, because that
    is the order the thesis pipeline uses.

    Why this exists: a bank transaction export mixes Purchases with Refunds,
    Withdrawals and Transfers. Frequency and Monetary must describe spending
    only -- a Refund row is not spending, and a Withdrawal would either inflate
    Monetary or get silently dropped later by the non-positive check, which
    biases the customer's profile without saying so.

    Matching is case-insensitive and whitespace-trimmed ("PURCHASE",
    " Purchase" and "purchase" all match "Purchase"), because uploaded files
    are not consistently formatted.

    Blank values: in include mode they never match (a row whose type is
    unknown is not provably a purchase, so it is dropped). In exclude mode
    they are KEPT -- an unknown type is not provably one of the excluded
    classes. That asymmetry is deliberate and `blank_rows` in the report is
    there so the UI can warn about it.

    Returns
    -------
    (kept_records, report)
        report keys: field, mode, allowed_values, rows_before, rows_after,
        kept_rows, excluded_rows, blank_rows, value_counts.
    """
    if not field or not str(field).strip():
        raise ValueError(
            "filter_transaction_types requires the name of the transaction-type "
            "column."
        )

    normalized_mode = str(mode or INCLUDE).strip().lower()
    if normalized_mode not in TRANSACTION_FILTER_MODES:
        raise ValueError(
            f"Unknown transaction filter mode {mode!r}. Expected one of "
            f"{', '.join(TRANSACTION_FILTER_MODES)}."
        )

    requested = [str(value).strip() for value in values if str(value).strip()]
    if not requested:
        raise ValueError(
            "filter_transaction_types requires at least one transaction-type "
            f"value (got {values!r})."
        )
    selected = {value.casefold() for value in requested}

    kept: List[Dict[str, Any]] = []
    counts: Dict[str, int] = {}
    blank_rows = 0

    for row in records:
        raw = row.get(field)
        is_blank = _is_missing(raw)
        label = _BLANK_LABEL if is_blank else str(raw).strip()
        counts[label] = counts.get(label, 0) + 1
        if is_blank:
            blank_rows += 1

        matches = (not is_blank) and str(raw).strip().casefold() in selected
        if matches != (normalized_mode == INCLUDE):
            continue
        kept.append(row)

    ordered_counts = dict(
        sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:_VALUE_COUNT_LIMIT]
    )
    if len(counts) > _VALUE_COUNT_LIMIT:
        ordered_counts["(nilai lain)"] = sum(
            count for label, count in counts.items() if label not in ordered_counts
        )

    report = {
        "field": str(field),
        "mode": normalized_mode,
        "allowed_values": requested,
        "rows_before": len(records),
        "rows_after": len(kept),
        "kept_rows": len(kept),
        "excluded_rows": len(records) - len(kept),
        "blank_rows": blank_rows,
        "value_counts": ordered_counts,
    }
    return kept, report

# Invalid/anomalous record filtering
def removed_invalid_records(records: List[Dict[str, Any]],
                            required_fields: List[str],
                            numeric_fields: Optional[List[str]]=None,
                            positive_fields: Optional[List[str]]=None,
                            date_fields: Optional[List[str]]=None,
                            date_format: Optional[str]=None,
                            keep_fields: Optional[List[str]]=None
							) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """
    Validate rows and return cleaned copies.

    Parameters
    ----------
    required_fields : fields that must be present and non-blank.
    numeric_fields : fields that must parse to a FINITE float.
    positive_fields : numeric fields that must be > 0.
    date_fields : fields that must parse as a date. New -- previously a
        malformed date slipped through cleaning and aborted the whole
        clustering run inside feature extraction.
    date_format : UI label ("DD/MM/YYYY") or raw strptime pattern. None =
        auto-detect per value.
    keep_fields : if given, the returned dicts contain only these fields.
        The upload path uses this to stop carrying 10 unused columns per
        transaction in server memory. Fields in numeric_fields/date_fields
        are stored in their PARSED form (float / datetime) so downstream
        feature extraction does not have to parse them a second time.

    Returns
    -------
    (cleaned_records, report)
        report keys: missing_required, non_numeric, non_positive,
        invalid_date, total_rows, kept_rows, dropped_rows.

    Each rejected row is counted exactly once (first failing check wins),
    so the numbers always add up to dropped_rows.
    """
    numeric_fields = numeric_fields or []
    positive_fields = positive_fields or []
    date_fields = date_fields or []

    cleaned = []
    report = {
        "missing_required": 0,
        "non_numeric": 0,
        "non_positive": 0,
        "invalid_date": 0,
        "total_rows": len(records),
        "kept_rows": 0,
        "dropped_rows": 0,
    }

    for row in records:
        if any(_is_missing(row.get(f)) for f in required_fields):
            report["missing_required"] += 1
            continue

        parsed: Dict[str, Any] = {}

        numeric_ok = True
        for f in numeric_fields:
            try:
                value = float(row[f])
            except (TypeError, ValueError, KeyError):
                numeric_ok = False
                break
            # Reject NaN and +/-inf: float() happily accepts "nan"/"inf",
            # and a single NaN amount silently destroys every mean.
            if not math.isfinite(value):
                numeric_ok = False
                break
            parsed[f] = value
        if not numeric_ok:
            report["non_numeric"] += 1
            continue
        
        if any(parsed.get(f, 0.0) <= 0.0 for f in positive_fields):
            report["non_positive"] += 1
            continue

        date_ok = True
        for f in date_fields:
            try:
                parsed[f] = parse_date(row[f], date_format=date_format)
            except (TypeError, ValueError, KeyError):
                date_ok = False
                break
        if not date_ok:
            report["invalid_date"] += 1
            continue

        if keep_fields is None:
            out = dict(row)
        else:
            out = {f: row.get(f) for f in keep_fields}
        out.update(parsed)
        cleaned.append(out)

    report["kept_rows"] = len(cleaned)
    report["dropped_rows"] = report["total_rows"] - len(cleaned)
    return cleaned, report

# IQR-based outlier capping
def iqr_bounds(values: np.ndarray, k: float = 1.5) -> Tuple[float, float]:
    values = np.asarray(values, dtype=float)
    q1 = np.percentile(values, 25)
    q3 = np.percentile(values, 75)
    iqr = q3 - q1
    return float(q1 - k * iqr), float(q3 + k * iqr)

def cap_outliers_iqr(values: np.ndarray, k: float = 1.5) -> Tuple[np.ndarray, float, float]:
    values = np.asarray(values, dtype=float)
    lower, upper = iqr_bounds(values, k=k)
    capped = np.clip(values, lower, upper)
    return capped, lower, upper

def cap_outlier_iqr_matrix(X: np.ndarray,
                           k: float = 1.5,
                           columns: Optional[List[int]] = None
                           ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    X = np.asarray(X, dtype=float)
    n_features = X.shape[1]
    target_cols = list(range(n_features)) if columns is None else columns
    
    X_capped = X.copy()
    lower_bounds = np.full(n_features, -np.inf, dtype=float)
    upper_bounds = np.full(n_features, np.inf, dtype=float)
    
    for j in target_cols:
        capped_col, lower, upper = cap_outliers_iqr(X[:, j], k=k)
        X_capped[:, j] = capped_col
        lower_bounds[j] = lower
        upper_bounds[j] = upper
    
    return X_capped, lower_bounds, upper_bounds

def log_transform_matrix(X: np.ndarray,
                         columns: List[int]) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    X_out = X.copy()
    for j in columns:
        X_out[:, j] = np.log1p(X_out[:, j])
    return X_out

def log_inverse_transform_matrix(X, columns):
    X = np.asarray(X, dtype=float)
    X_out = X.copy()
    for j in columns:
        X_out[:, j] = np.expm1(X_out[:, j])
    return X_out

def conditional_log_transform_matrix(
    X: np.ndarray,
    columns: List[int],
    skew_threshold: float = 1.0,
    verbose: bool = True,
    precomputed_skewness: Optional[Dict[int, float]] = None
) -> Tuple[np.ndarray, Dict[int, bool]]:
    """
    Apply log1p ONLY to columns whose absolute skewness exceeds the
    threshold. Columns that are already approximately symmetric are
    left untouched.

    Rationale
    ---------
    Log transformation is beneficial for heavy-tailed distributions
    (|skew| > 1.0). For distributions that are already close to
    symmetric (|skew| < 0.5), applying log transform tends to:
      (a) overcorrect, flipping the skew to the opposite sign, and
      (b) compress variance in the upper tail, reducing the ability
          of distance-based clustering (e.g. K-Means++) to separate
          high-value customers.

    Threshold reference
    -------------------
    Bulmer (1979) classifies |skew| < 0.5 as "fairly symmetric",
    0.5 <= |skew| < 1.0 as "moderately skewed", and |skew| >= 1.0
    as "highly skewed". Hair et al. (2019) use |skew| > 1.0 as the
    threshold beyond which deviation from normality is significant.

    Parameters
    ----------
    X : np.ndarray of shape (n_samples, n_features)
    columns : list of int
        Indices of columns to test for log transformation.
    skew_threshold : float, default 1.0
        Absolute skewness above which a column is log-transformed.
    verbose : bool, default True
        If True, print per-column decision to stdout.

    Returns
    -------
    X_out : np.ndarray
        Transformed matrix.
    applied : dict[int, bool]
        Mapping {column_index: whether_log_was_applied}.
    """
    X = np.asarray(X, dtype=float)
    X_out = X.copy()
    applied: Dict[int, bool] = {}

    for j in columns:
        # Callers that already computed skewness (clustering_service does,
        # for the report) can pass it in instead of paying for a second
        # full pass over the column.
        if precomputed_skewness is not None and j in precomputed_skewness:
            sk = precomputed_skewness[j]
        else:
            sk = _compute_skewness(X_out[:, j])
        if abs(sk) > skew_threshold:
            X_out[:, j] = np.log1p(X_out[:, j])
            applied[j] = True
            if verbose:
                print(
                    f"[conditional_log] Column {j}: skew={sk:.3f} "
                    f"-> LOG APPLIED"
                )
        else:
            applied[j] = False
            if verbose:
                print(
                    f"[conditional_log] Column {j}: skew={sk:.3f} "
                    f"-> SKIPPED (already symmetric)"
                )

    return X_out, applied