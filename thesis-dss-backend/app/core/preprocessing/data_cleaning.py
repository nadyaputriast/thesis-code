from typing import List, Dict, Any, Tuple, Optional
import numpy as np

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
    
def remove_duplicates(records: List[Dict[str, Any]],
                      key_fields: Optional[List[str]]) -> Tuple[List[Dict[str, Any]], int]:
    seen = set()
    deduped = []
    for row in records:
        if key_fields is None:
            key = tuple(sorted(
                ((str(k), _hashable(v)) for k, v in row.items()),
                key=lambda kv: kv[0],
            ))
        else:
            key = tuple(_hashable(row.get(f)) for f in key_fields)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(row)
    return deduped, len(records) - len(deduped)

# Invalid/anomalous record filtering
def removed_invalid_records(records: List[Dict[str, Any]],
                            required_fields: List[str],
                            numeric_fields: Optional[List[str]]=None,
                            positive_fields: Optional[List[str]]=None
							) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    numeric_fields = numeric_fields or []
    positive_fields = positive_fields or []
    
    cleaned = []
    report = {"missing_required": 0, "non_numeric": 0, "non_positive": 0}
    
    for row in records:
        if any(row.get(f) in (None, "") for f in required_fields):
            report["missing_required"] += 1
            continue
        
        numeric_ok = True
        parsed = {}
        for f in numeric_fields:
            try:
                parsed[f] = float(row[f])
            except (TypeError, ValueError, KeyError):
                numeric_ok = False
                break
        if not numeric_ok:
            report["non_numeric"] += 1
            continue
        
        if any(parsed.get(f, 0.0) <= 0.0 for f in positive_fields):
            report["non_positive"] += 1
            continue
        
        cleaned.append(row)
        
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
    verbose: bool = True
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