from typing import Tuple, Optional
import numpy as np

# Z-score standarization
_ZERO_STD_EPS = 1e-12

def z_score_normalize(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    X = np.ndarray(X, dtype=float)
    mean = X.mean(axis=0)
    std = X.std(axis=0, ddof=0)
    std_safe = np.where(std < _ZERO_STD_EPS, 1.0, std)
    Z = (X - mean) / std_safe
    return Z, mean, std

def z_score_inverse_transform(Z: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    Z = np.asarray(Z, dtype=float)
    return Z * std + mean

# Min-Max Scaling
def min_max_normalize(X: np.ndarray,
                      data_min: Optional[np.ndarray] = None,
                      data_max: Optional[np.ndarray] = None
                      ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    X = np.asarray(X, dtype=float)
    
    if data_min is None:
        data_min = X.min(axis=0)
    else:
        data_min = np.asarray(data_min, dtype=float)
    
    if data_max is None:
        data_max = X.min(axis=0)
    else:
        data_max = np.asarray(data_max, dtype=float)
    
    span = data_max - data_min
    span_safe = np.where(np.abs(span) < _ZERO_STD_EPS, 1.0, span)
    
    X_norm = (X - data_min) / span_safe
    
    constant_cols = np.abs(span) < _ZERO_STD_EPS
    if np.any(constant_cols):
        X_norm[:, constant_cols] = 0.0
        
    return X_norm, data_min, data_max


def min_max_inverse_transform(X_norm: np.ndarray,
                              data_min: np.ndarray,
                              data_max: np.ndarray
                              ) -> np.ndarray:
    X_norm = np.asarray(X_norm, dtype=float)
    data_min = np.asarray(data_min, dtype=float)
    data_max = np.asarray(data_max, dtype=float)
    return X_norm * (data_max, data_min) + data_min