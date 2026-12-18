"""
Application configuration, read from environment variables (see
.env.example for the documented list).
 
No pydantic-settings dependency here -- requirements.txt doesn't include
it, and the config surface is small enough that plain os.getenv() reads
are simpler than pulling in a new dependency just for this.
 
Validation runs once, at import time (when `settings = Settings()` is
constructed below), and raises RuntimeError immediately if the
combination of ENVIRONMENT + CORS_ORIGINS looks unsafe. This means a
misconfigured production deploy fails at process startup -- before it
ever accepts a single request -- rather than quietly running with a
wrong or unintentionally-open CORS policy that only gets noticed when
the real frontend can't reach it (or worse, when something else
unexpectedly can).
"""

import os
from typing import List

from dotenv import load_dotenv

load_dotenv()

_VALID_ENVIRONMENTS = {"development", "staging", "production"}
_DEV_HOST_MARKERS = ("localhost", "127.0.0.1", "0.0.0.0")

def _get_cors_origins() -> List[str]:
    raw = os.getenv(
        "CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    )
    return [origin.strip() for origin in raw.split(",") if origin.strip()]

def _get_csv_list(name: str, default: str) -> List[str]:
    """Comma-separated env var -> list of non-empty, whitespace-trimmed values."""
    raw = os.getenv(name, default)
    return [value.strip() for value in raw.split(",") if value.strip()]

class Settings:
    def __init__(self):
        self.APP_NAME = os.getenv("APP_NAME", "thesis-dss-backend")
        self.APP_VERSION = os.getenv("APP_VERSION", "0.1.0")
        self.ENVIRONMENT = os.getenv("ENVIRONMENT", "development").lower()
        self.CORS_ORIGINS: List[str] = _get_cors_origins()
        self.SESSION_TIMEOUT_MINUTES: int = int(os.getenv("SESSION_TIMEOUT_MINUTES", "30"))
        self.JWT_SECRET_KEY: str = os.getenv("JWT_SECRET_KEY", "")
        self.JWT_EXPIRE_HOURS: int = int(os.getenv("JWT_EXPIRE_HOURS", "24"))

        # -- Upload / ingestion -------------------------------------------
        self.MAX_UPLOAD_MB: int = int(os.getenv("MAX_UPLOAD_MB", "50"))
        self.MAX_UPLOAD_ROWS: int = int(os.getenv("MAX_UPLOAD_ROWS", "500000"))
        # How long a parsed file waits for the user to confirm column
        # mapping. Parsing happens once; the upload call reuses the cache.
        self.UPLOAD_STAGING_TTL_MINUTES: int = int(
            os.getenv("UPLOAD_STAGING_TTL_MINUTES", "30")
        )
        self.UPLOAD_STAGING_MAX_ENTRIES: int = int(
            os.getenv("UPLOAD_STAGING_MAX_ENTRIES", "8")
        )

        # -- Clustering ---------------------------------------------------
        self.CLUSTERING_K_MIN: int = int(os.getenv("CLUSTERING_K_MIN", "3"))
        self.CLUSTERING_K_MAX: int = int(os.getenv("CLUSTERING_K_MAX", "10"))
        # How the final k is picked from the elbow sweep:
        #   "silhouette" (default) = argmax of the mean silhouette over the
        #       searched range. This is what the thesis notebook does: it
        #       reports the elbow k (6 for RFM on the thesis data) but selects
        #       k=3, the silhouette maximum.
        #   "elbow" = the chord-distance elbow detector (previous behaviour).
        self.CLUSTERING_K_SELECTION: str = os.getenv(
            "CLUSTERING_K_SELECTION", "silhouette"
        ).strip().lower()
        self.CLUSTERING_N_INIT: int = int(os.getenv("CLUSTERING_N_INIT", "10"))
        self.CLUSTERING_PARALLEL_MODELS: bool = os.getenv(
            "CLUSTERING_PARALLEL_MODELS", "true"
        ).strip().lower() in {"1", "true", "yes", "on"}
        # Silhouette is O(n^2). Above this many customers it is evaluated
        # on a deterministic stratified sample (and flagged as such).
        # Set to 0 to always compute exactly.
        self.SILHOUETTE_SAMPLE_SIZE: int = int(
            os.getenv("SILHOUETTE_SAMPLE_SIZE", "10000")
        )
        # Asynchronous run bookkeeping. These are operational limits, not
        # clustering parameters: they never change the computed result.
        # Two workers stop one slow session from blocking every other user;
        # raise this only when the host has CPU headroom, since each run can
        # also parallelise RFM and LRFM internally.
        self.CLUSTERING_JOB_WORKERS: int = max(
            1, int(os.getenv("CLUSTERING_JOB_WORKERS", "2"))
        )
        # How long a finished job (and its result) stays pollable so the
        # browser can collect a late response.
        self.CLUSTERING_JOB_RETENTION_MINUTES: int = max(
            1, int(os.getenv("CLUSTERING_JOB_RETENTION_MINUTES", "60"))
        )

        # -- Transaction selection ---------------------------------------
        # Default values kept by the transaction-type filter when the client
        # maps a type column but does not name the values. "Purchase" matches
        # the thesis notebook (only spending is clustered).
        self.TRANSACTION_TYPE_VALUES: List[str] = _get_csv_list(
            "TRANSACTION_TYPE_VALUES", "Purchase"
        )
        # What to do with those values:
        #   "include" (default) = analyse ONLY these transaction types.
        #   "exclude"           = analyse everything EXCEPT these types.
        # This is only the fallback; the upload screen sends the user's choice
        # explicitly. It is configurable so a deployment can switch the default
        # without a code change.
        self.TRANSACTION_TYPE_MODE: str = os.getenv(
            "TRANSACTION_TYPE_MODE", "include"
        ).strip().lower()

        self.DATABASE_URL: str = os.getenv("DATABASE_URL", "").strip()

        self._validate()
    
    def _validate(self) -> None:
        if not self.JWT_SECRET_KEY:
            raise RuntimeError(
                "JWT_SECRET_KEY is not set. Generate one with: "
                "python -c \"import secrets; print(secrets.token_urlsafe(48))\" "
                "and put it in .env."
            )
        if self.ENVIRONMENT == "production" and (
            len(self.JWT_SECRET_KEY) < 32 or "change-me" in self.JWT_SECRET_KEY
        ):
            raise RuntimeError(
                "JWT_SECRET_KEY must be a random string of >= 32 chars in production "
                "(and must not contain the 'change-me' placeholder)."
            )

        if self.ENVIRONMENT not in _VALID_ENVIRONMENTS:
            raise RuntimeError(
				f"ENVIRONMENT='{self.ENVIRONMENT}' is not valid. Must be one of {_VALID_ENVIRONMENTS}. Check your .env file."
			)

        if self.CLUSTERING_K_SELECTION not in {"silhouette", "elbow"}:
            raise RuntimeError(
                f"CLUSTERING_K_SELECTION='{self.CLUSTERING_K_SELECTION}' is not valid. "
                f"Must be 'silhouette' or 'elbow'."
            )

        if not self.TRANSACTION_TYPE_VALUES:
            raise RuntimeError(
                "TRANSACTION_TYPE_VALUES is empty. Set at least one value "
                "(e.g. TRANSACTION_TYPE_VALUES=Purchase), or leave it unset to "
                "use the default 'Purchase'."
            )

        if self.TRANSACTION_TYPE_MODE not in {"include", "exclude"}:
            raise RuntimeError(
                f"TRANSACTION_TYPE_MODE='{self.TRANSACTION_TYPE_MODE}' is not valid. "
                f"Must be 'include' (analyse only the listed types) or 'exclude' "
                f"(analyse everything except the listed types)."
            )
        
        if not self.CORS_ORIGINS:
            raise RuntimeError(
				"CORS_ORIGINS is empty. Every development (dev or staging or prod) needs at least one allowed frontend origin, or the frontend can never call this API. Set it in .env, e.g. CORS_ORIGINS=http://localhost:5173,http://127.0.0.1:5173"
			)
        
        if self.ENVIRONMENT == "production":
            dev_looking = [
				origin for origin in self.CORS_ORIGINS
				if any(marker in origin for marker in _DEV_HOST_MARKERS)
			]
            if dev_looking:
                raise RuntimeError(
					f"ENVIRONMENT=production but CORS_ORIGINS still contains a development-looking origin: {dev_looking}. "
                    f"This is refused on purpose -- shipping a dev CORS origin to production either silently blocks your real frontend (if that's all that's listed) or, if a real origin was ALSO left in, is just a leftover nobody meant to ship. Set CORS_ORIGINS to your actual production frontend origin(s) only, e.g CORS_ORIGINS=https://your-frontend-domain.com"
				)
            
            non_https = [
                origin
                for origin in self.CORS_ORIGINS
                if not origin.startswith("https://")
            ]
            if non_https:
                raise RuntimeError(
                    f"ENVIRONMENT=production but CORS_ORIGINS contains non-HTTPS "
                    f"origin(s): {non_https}. Every production frontend origin must "
                    f"use https://; a mixed http/https allowlist still lets a "
                    f"plaintext origin make credentialed cross-origin requests. "
                    f"Set CORS_ORIGINS to HTTPS origins only."
                )
                
settings = Settings()