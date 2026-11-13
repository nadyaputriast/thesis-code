"""Excel/JSON export builders (app/services/export_service.py)."""

import io
import json

import numpy as np
import pandas as pd
import pytest
from openpyxl import load_workbook

from app.db import metadata_repo
from app.db.session_store import session_store
from app.services.export_service import ExportService

SHEETS = [
    "01_dim_cluster",
    "02_dim_alternative",
    "03_vikor_rankings",
    "04_vikor_strategy_distances",
    "05_sensitivity_grid",
    "06_fahp_weights",
]


def _vikor_result() -> dict:
    evaluations = []
    for cluster_index in (0, 1):
        evaluations.append(
            {
                "cluster_index": cluster_index,
                "strategy_distances": [0.1 * (i + 1) for i in range(6)],
                "sensitivity_analysis": {
                    "trs_full_percent": 90.0 - cluster_index,
                    "trs_unique_percent": 85.0 - cluster_index,
                },
                "recommended_ranking": [
                    {
                        "rank": i + 1,
                        "alternative_index": i,
                        "alternative_label": metadata_repo.VIKOR_STRATEGY_LABELS[i],
                        "Q": 0.1 * i,
                        "is_valid_compromise": i == 0,
                    }
                    for i in range(6)
                ],
            }
        )
    return {
        "status": "success",
        "v": 0.5,
        "beta": 0.7,
        "total_clusters": 2,
        "cluster_evaluations": evaluations,
    }


def _stability_report(offset: float = 0.0) -> dict:
    return {
        "trs_full_percent": 80.0 + offset,
        "trs_unique_percent": 75.0 + offset,
        "baseline_v": 0.5,
        "baseline_beta": 0.0,
        "scenarios": [
            {
                "v": 0.0,
                "beta": 0.0,
                "ranking": [0, 1, 2, 3, 4, 5],
                "spearman_rho": 1.0,
                "top_stable": True,
            },
            {
                "v": 0.5,
                "beta": 0.7,
                "ranking": [1, 0, 2, 3, 4, 5],
                "spearman_rho": 0.9,
                "top_stable": False,
            },
        ],
    }


def _seed(clustering_result, fahp_result, vikor_result=None):
    sid = session_store.create_session(company_id=1)
    session_store.set(sid, "clustering_result", clustering_result)
    session_store.set(sid, "fahp_hierarchical_result", fahp_result)
    session_store.set(sid, "vikor_result", vikor_result or _vikor_result())
    session_store.set(sid, "stability_report:cluster_0", _stability_report())
    session_store.set(sid, "stability_report:cluster_1", _stability_report(1.0))
    return sid


# ---------------------------------------------------------------- session guard

def test_missing_session_is_rejected():
    with pytest.raises(ValueError, match="not found or expired"):
        ExportService.to_excel_bytes("does-not-exist")
    with pytest.raises(ValueError, match="not found or expired"):
        ExportService.to_json_bytes("does-not-exist")


def test_excel_names_the_missing_upstream_step(clustering_result, fahp_result):
    sid = session_store.create_session(company_id=1)
    with pytest.raises(ValueError, match="/api/clustering/compare"):
        ExportService.to_excel_bytes(sid)

    session_store.set(sid, "clustering_result", clustering_result)
    with pytest.raises(ValueError, match="/api/fahp/calculate-hierarchy"):
        ExportService.to_excel_bytes(sid)

    session_store.set(sid, "fahp_hierarchical_result", fahp_result)
    with pytest.raises(ValueError, match="/api/vikor/calculate"):
        ExportService.to_excel_bytes(sid)


def test_json_export_requires_the_whole_pipeline(clustering_result):
    sid = session_store.create_session(company_id=1)
    session_store.set(sid, "clustering_result", clustering_result)
    with pytest.raises(ValueError, match="Complete the full pipeline"):
        ExportService.to_json_bytes(sid)


# ------------------------------------------------------------------- JSON

def test_json_export_contains_every_stage_and_is_valid_json(
    clustering_result, fahp_result
):
    sid = _seed(clustering_result, fahp_result)
    payload = json.loads(ExportService.to_json_bytes(sid))

    assert payload["session_id"] == sid
    assert payload["clustering"]["winning_model"] == "RFM"
    assert payload["fahp"]["criteria_labels"] == fahp_result["criteria_labels"]
    assert payload["vikor"]["total_clusters"] == 2


def test_json_export_coerces_numpy_scalars_and_arrays(
    clustering_result, fahp_result
):
    sid = _seed(clustering_result, fahp_result)
    session_store.set(
        sid,
        "vikor_result",
        {
            "np_int": np.int64(3),
            "np_float": np.float64(0.25),
            "np_array": np.array([1.0, 2.0]),
        },
    )

    payload = json.loads(ExportService.to_json_bytes(sid))
    assert payload["vikor"] == {
        "np_int": 3,
        "np_float": 0.25,
        "np_array": [1.0, 2.0],
    }


def test_json_default_rejects_unknown_objects():
    with pytest.raises(TypeError, match="not JSON serializable"):
        ExportService._json_default(object())


# ------------------------------------------------------------------ Excel

def test_excel_export_has_all_sheets_rows_and_real_tables(
    clustering_result, fahp_result
):
    sid = _seed(clustering_result, fahp_result)
    data = ExportService.to_excel_bytes(sid)

    assert data[:2] == b"PK"  # xlsx is a zip container

    frames = pd.read_excel(io.BytesIO(data), sheet_name=None)
    assert list(frames) == SHEETS
    assert len(frames["01_dim_cluster"]) == 2
    assert len(frames["02_dim_alternative"]) == 6
    assert len(frames["03_vikor_rankings"]) == 12
    assert len(frames["04_vikor_strategy_distances"]) == 12
    assert len(frames["05_sensitivity_grid"]) == 4
    assert len(frames["06_fahp_weights"]) == 8

    workbook = load_workbook(io.BytesIO(data))
    assert "tbl_dim_cluster" in workbook["01_dim_cluster"].tables
    assert "tbl_vikor_rankings" in workbook["03_vikor_rankings"].tables
    assert "tbl_fahp_weights" in workbook["06_fahp_weights"].tables


def test_add_excel_table_skips_empty_frames():
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        pd.DataFrame().to_excel(writer, sheet_name="empty", index=False)
        ExportService._add_excel_table(
            writer.sheets["empty"], pd.DataFrame(), "tbl_empty"
        )

    workbook = load_workbook(io.BytesIO(buffer.getvalue()))
    assert len(workbook["empty"].tables) == 0


# --------------------------------------------------------- frame builders

def test_dim_cluster_rfm_counts_labels_and_names_centroids(clustering_result):
    frame = ExportService._build_dim_cluster(
        clustering_result, _vikor_result()
    )
    assert list(frame.columns) == [
        "cluster_index",
        "winning_model",
        "n_customers",
        "trs_full_percent",
        "trs_unique_percent",
        "centroid_recency",
        "centroid_frequency",
        "centroid_monetary",
    ]
    assert frame["n_customers"].tolist() == [3, 3]
    assert frame["trs_full_percent"].tolist() == [90.0, 89.0]


def test_dim_cluster_lrfm_uses_four_feature_names(clustering_result):
    clustering_result["winning_model"] = "LRFM"
    clustering_result["centroids_raw"] = [
        [1.0, 10.0, 2.0, 100.0],
        [2.0, 90.0, 8.0, 900.0],
    ]
    frame = ExportService._build_dim_cluster(
        clustering_result, {"cluster_evaluations": []}
    )
    assert "centroid_length" in frame.columns
    assert len(frame.columns) == 9
    assert frame["n_customers"].tolist() == [3, 3]


def test_dim_alternative_uses_ranking_labels_when_present():
    frame = ExportService._build_dim_alternative(_vikor_result())
    assert frame["strategy_label"].tolist() == metadata_repo.VIKOR_STRATEGY_LABELS


def test_dim_alternative_falls_back_to_defaults_and_generates_extra_names():
    frame = ExportService._build_dim_alternative(
        {
            "cluster_evaluations": [
                {
                    "recommended_ranking": [
                        {"alternative_index": 0, "alternative_label": "Custom"},
                        {"alternative_index": 1, "alternative_label": None},
                    ]
                }
            ]
        }
    )
    # n_alternatives is inferred from the ranking length (2), so every row is
    # filled from metadata_repo; "Custom" wins for index 0.
    assert frame["strategy_label"].tolist() == [
        "Custom",
        metadata_repo.VIKOR_STRATEGY_LABELS[1],
    ]

    default_frame = ExportService._build_dim_alternative({"cluster_evaluations": []})
    assert default_frame["strategy_label"].tolist() == (
        metadata_repo.VIKOR_STRATEGY_LABELS
    )


def test_vikor_rankings_and_distances_build_long_fact_tables():
    rankings = ExportService._build_vikor_rankings(_vikor_result())
    assert list(rankings.columns) == [
        "cluster_index",
        "alternative_index",
        "rank",
        "Q_modified",
        "is_valid_compromise",
    ]
    assert len(rankings) == 12
    assert bool(rankings.loc[0, "is_valid_compromise"]) is True

    distances = ExportService._build_vikor_distances(_vikor_result())
    assert list(distances.columns) == [
        "cluster_index",
        "alternative_index",
        "D_norm",
    ]
    assert len(distances) == 12
    assert distances.loc[0, "D_norm"] == pytest.approx(0.1)


def test_vikor_rankings_tolerate_missing_q_value():
    frame = ExportService._build_vikor_rankings(
        {
            "cluster_evaluations": [
                {
                    "cluster_index": 0,
                    "recommended_ranking": [
                        {
                            "alternative_index": 0,
                            "rank": 1,
                            "Q": None,
                            "is_valid_compromise": False,
                        }
                    ],
                }
            ]
        }
    )
    assert pd.isna(frame.loc[0, "Q_modified"])


def test_sensitivity_grid_reads_each_clusters_cached_report(
    clustering_result, fahp_result
):
    sid = _seed(clustering_result, fahp_result)
    frame = ExportService._build_sensitivity_grid(sid, _vikor_result())

    assert len(frame) == 4
    assert frame["cluster_index"].tolist() == [0, 0, 1, 1]
    assert frame["top_rank_alternative"].tolist() == [0, 1, 0, 1]
    assert frame["top_stable"].tolist() == [True, False, True, False]


def test_sensitivity_grid_skips_clusters_without_a_report(
    clustering_result, fahp_result
):
    sid = _seed(clustering_result, fahp_result)
    session_store.delete(sid, "stability_report:cluster_1")
    frame = ExportService._build_sensitivity_grid(sid, _vikor_result())
    assert len(frame) == 2
    assert set(frame["cluster_index"]) == {0}


def test_fahp_weights_follow_criteria_labels_and_default_missing_to_zero():
    frame = ExportService._build_fahp_weights(
        {
            "weights_dict": {"A": 0.5, "B": 0.25},
            "criteria_labels": ["B", "A", "Missing"],
        }
    )
    assert frame["criteria_label"].tolist() == ["B", "A", "Missing"]
    assert frame["weight"].tolist() == [0.25, 0.5, 0.0]


def test_fahp_weights_without_labels_preserve_dict_order():
    frame = ExportService._build_fahp_weights(
        {"weights_dict": {"B": 0.75, "A": 0.25}}
    )
    assert frame["criteria_label"].tolist() == ["B", "A"]
    assert frame["weight"].tolist() == [0.75, 0.25]
