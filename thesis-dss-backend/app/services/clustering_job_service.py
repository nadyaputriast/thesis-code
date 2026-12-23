"""
Asynchronous runner for the RFM/LRFM clustering pipeline.

The HTTP layer starts a job here and returns immediately. The actual
preprocessing / RFM extraction / elbow+s silhouette search / K-Means++ work
runs in a dedicated worker thread, which keeps the request well below
Cloudflare's 524 threshold. Progress is published to ``clustering_job_store``
and the browser polls it.

This module deliberately does NOT reimplement any mathematics. It calls the
exact same ``ClusteringService.execute_pipeline`` used by the old synchronous
endpoint and only adds progress callbacks around its stages.
"""

from __future__ import annotations

import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional

from app.config import settings
from app.db.clustering_job_store import clustering_job_store
from app.db.session_store import SessionNotFoundError, session_store
from app.services.clustering_service import ClusteringService
from app.services.vikor_service import invalidate_vikor_cache

logger = logging.getLogger(__name__)


def _feature_detail_to_json(detail: dict) -> dict:
    """
    ClusteringService returns numpy arrays. Pydantic/FastAPI cannot serialize
    those, and the failure happens at RESPONSE time -- after the whole
    pipeline has already run. Convert explicitly here, exactly like the old
    synchronous route did, so the completed payload keeps the same JSON shape.
    """
    sample_size = detail.get("silhouette_sample_size")
    return {
        "optimal_k": int(detail["optimal_k"]),
        "elbow_k": int(detail.get("elbow_k", detail["optimal_k"])),
        "k_best_silhouette": int(detail.get("k_best_silhouette", detail["optimal_k"])),
        "k_selection_rule": str(detail.get("k_selection_rule", "elbow")),
        "silhouette_score": float(detail["silhouette_score"]),
        "silhouette_sampled": bool(detail.get("silhouette_sampled", False)),
        "silhouette_sample_size": int(sample_size) if sample_size is not None else None,
        "silhouette_curve": [
            {
                "k": int(point["k"]),
                "silhouette": float(point["silhouette"]),
                "sampled": bool(point.get("sampled", False)),
            }
            for point in detail.get("silhouette_curve", [])
        ],
        "wcss": float(detail["wcss"]),
        "centroids_raw": detail["centroids_raw"].tolist(),
        "labels": detail["labels"].tolist(),
        "cluster_sizes": [int(n) for n in detail.get("cluster_sizes", [])],
        "data_min": detail["data_min"].tolist(),
        "data_max": detail["data_max"].tolist(),
        "k_range": {
            "min": int(detail["k_range"]["min"]),
            "max": int(detail["k_range"]["max"]),
        },
        "elbow_curve": [
            {"k": int(point["k"]), "wcss": float(point["wcss"])}
            for point in detail["elbow_curve"]
        ],
        "preprocessing_trace": detail["preprocessing_trace"],
        # _correlation_matrix() already returns plain Python floats/None, so
        # this is JSON-serializable.
        "feature_correlation": detail.get("feature_correlation"),
    }


def build_clustering_response(result: dict) -> dict:
    """Convert the service result into the exact legacy response payload."""
    return {
        "status": "success",
        "cleaning_report": result["cleaning_report"],
        "winning_model": result["winning_model"],
        "winning_k": result["winning_k"],
        "winning_silhouette_score": result["winning_silhouette_score"],
        "centroids_raw": result["centroids_raw"].tolist(),
        "data_min": result["data_min"].tolist(),
        "data_max": result["data_max"].tolist(),
        "preprocessing": result["preprocessing"],
        "rfm_details": _feature_detail_to_json(result["rfm_details"]),
        "lrfm_details": _feature_detail_to_json(result["lrfm_details"]),
    }


_executor: Optional[ThreadPoolExecutor] = None
_executor_lock = threading.Lock()


def _get_executor() -> ThreadPoolExecutor:
    """
    Lazily create the worker pool.

    This is re-created after shutdown so a process (or a test suite) that
    starts the app more than once does not inherit a dead executor.
    """
    global _executor
    with _executor_lock:
        if _executor is None:
            _executor = ThreadPoolExecutor(
                max_workers=settings.CLUSTERING_JOB_WORKERS,
                thread_name_prefix="clustering-job",
            )
        return _executor


def _run_job(
    job_id: str,
    session_id: str,
    raw_records: List[Dict[str, Any]],
    field_mapping: Dict[str, Any],
) -> None:
    def report(step: str, progress_percent: int, message: str) -> None:
        # Progress reporting is best-effort. A job whose UI update fails must
        # still finish; the computation is the source of truth.
        try:
            clustering_job_store.update_progress(
                job_id,
                step=step,
                progress_percent=progress_percent,
                message=message,
            )
        except Exception:  # pragma: no cover - defensive
            logger.exception("Failed to update clustering job %s progress", job_id)

    try:
        result = ClusteringService.execute_pipeline(
            records=raw_records,
            customer_id_field=field_mapping["customer_id_field"],
            date_field=field_mapping["date_field"],
            amount_field=field_mapping["amount_field"],
            transaction_id_field=field_mapping.get("transaction_id_field"),
            date_format=field_mapping.get("date_format"),
            transaction_type_field=field_mapping.get("transaction_type_field"),
            transaction_type_values=field_mapping.get("transaction_type_values"),
            progress=report,
        )
        response_payload = build_clustering_response(result)

        # Cache it for the downstream FAHP/VIKOR steps and for GET /result.
        # While the browser polls, each status request refreshes the session,
        # so expiry mid-run is rare. If it does happen, the status endpoint
        # will already be rejecting the poll, and the result cannot be cached.
        try:
            session_store.set(session_id, "clustering_result", response_payload)
            # New centroids / cluster count invalidate any VIKOR ranking and
            # sweep computed from the previous clustering result.
            invalidate_vikor_cache(session_id)
        except SessionNotFoundError:
            logger.warning(
                "Clustering job %s finished after session %s expired; "
                "result was not cached.",
                job_id,
                session_id,
            )

        clustering_job_store.complete(job_id, response_payload)
    except ValueError as exc:
        # Structural input problems the user can act on: too few customers,
        # nothing left after cleaning, unmappable dates, etc.
        clustering_job_store.fail(job_id, str(exc))
    except Exception:
        logger.exception("Clustering job %s failed unexpectedly", job_id)
        clustering_job_store.fail(
            job_id,
            "Terjadi kesalahan internal saat menjalankan clustering. "
            "Periksa log backend lalu coba lagi.",
        )


def start_clustering_job(
    *,
    session_id: str,
    company_id: int,
    raw_records: List[Dict[str, Any]],
    field_mapping: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Register and enqueue a job, returning its status immediately.

    If this session already has an active job, that job is returned instead of
    starting a duplicate run.
    """
    snapshot, created = clustering_job_store.start(session_id, company_id)
    if not created:
        return snapshot

    job_id = snapshot["job_id"]
    try:
        _get_executor().submit(
            _run_job,
            job_id,
            session_id,
            raw_records,
            field_mapping,
        )
    except Exception:
        logger.exception("Could not enqueue clustering job %s", job_id)
        clustering_job_store.fail(
            job_id,
            "Tidak dapat memulai pekerjaan clustering di server. Coba lagi.",
        )
        return clustering_job_store.get(job_id, session_id=session_id) or snapshot

    return clustering_job_store.get(job_id, session_id=session_id) or snapshot


def get_clustering_job(
    job_id: str,
    *,
    session_id: str,
    company_id: int,
) -> Optional[Dict[str, Any]]:
    return clustering_job_store.get(
        job_id,
        session_id=session_id,
        company_id=company_id,
    )


def get_active_clustering_job(
    *,
    session_id: str,
    company_id: int,
) -> Optional[Dict[str, Any]]:
    """Resolve the active job for a session without requiring its job id."""
    return clustering_job_store.get_active_for_session(
        session_id,
        company_id=company_id,
    )


def shutdown_clustering_jobs() -> None:
    """Stop accepting new jobs. Called from the app lifespan on shutdown."""
    global _executor
    with _executor_lock:
        executor = _executor
        _executor = None
    if executor is not None:
        executor.shutdown(wait=False, cancel_futures=True)
