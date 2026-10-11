import io
import json
from collections import Counter
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from openpyxl.worksheet.table import Table, TableStyleInfo
from openpyxl.utils import get_column_letter

from app.db import metadata_repo
from app.db.session_store import session_store


class ExportService:
    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @staticmethod
    def to_excel_bytes(session_id: str) -> bytes:
        """
        Build the full multi-sheet Excel workbook for a session.

        Sheet order (numeric prefixes keep the tab bar and Power BI's
        field list stable across versions):

            01_dim_cluster
            02_dim_alternative
            03_vikor_rankings
            04_vikor_strategy_distances
            05_sensitivity_grid
            06_fahp_weights

        Raises
        ------
        ValueError
            If the session is missing any upstream result
            (clustering_result / fahp_hierarchical_result /
            vikor_result). The message names the endpoint to re-run.
        """
        ExportService._require_session(session_id)

        clustering_result = ExportService._require(
            session_id, "clustering_result",
            "Run POST /api/clustering/compare first.",
        )
        fahp_result = ExportService._require(
            session_id, "fahp_hierarchical_result",
            "Run POST /api/fahp/calculate-hierarchy first.",
        )
        vikor_result = ExportService._require(
            session_id, "vikor_result",
            "Run POST /api/vikor/calculate first.",
        )

        dim_cluster = ExportService._build_dim_cluster(
            clustering_result, vikor_result
        )
        dim_alternative = ExportService._build_dim_alternative(vikor_result)
        rankings = ExportService._build_vikor_rankings(vikor_result)
        distances = ExportService._build_vikor_distances(vikor_result)
        sensitivity = ExportService._build_sensitivity_grid(
            session_id, vikor_result
        )
        fahp_weights = ExportService._build_fahp_weights(fahp_result)

        sheets = {
            "01_dim_cluster": (dim_cluster, "tbl_dim_cluster"),
            "02_dim_alternative": (dim_alternative, "tbl_dim_alternative"),
            "03_vikor_rankings": (rankings, "tbl_vikor_rankings"),
            "04_vikor_strategy_distances": (
                distances, "tbl_vikor_strategy_distances"
            ),
            "05_sensitivity_grid": (sensitivity, "tbl_sensitivity_grid"),
            "06_fahp_weights": (fahp_weights, "tbl_fahp_weights"),
        }

        buffer = io.BytesIO()
        with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
            for sheet_name, (df, table_name) in sheets.items():
                df.to_excel(writer, sheet_name=sheet_name, index=False)
                ExportService._add_excel_table(
                    writer.sheets[sheet_name], df, table_name
                )
        buffer.seek(0)
        return buffer.getvalue()

    @staticmethod
    def to_json_bytes(session_id: str) -> bytes:
        """
        Full session dump as JSON. For programmatic consumers
        (reproducibility scripts, dashboard prototypes, etc.).

        Top-level keys mirror the Excel sheets: 'clustering', 'fahp',
        'vikor', plus 'session_id' and 'sheets' (the same dicts that
        would be written as Excel rows).
        """
        ExportService._require_session(session_id)

        clustering_result = session_store.get(session_id, "clustering_result")
        fahp_result = session_store.get(session_id, "fahp_hierarchical_result")
        vikor_result = session_store.get(session_id, "vikor_result")

        if not (clustering_result and fahp_result and vikor_result):
            raise ValueError(
                "Cannot export JSON: session is missing at least one of "
                "clustering_result / fahp_hierarchical_result / vikor_result. "
                "Complete the full pipeline first."
            )

        payload = {
            "session_id": session_id,
            "clustering": clustering_result,
            "fahp": fahp_result,
            "vikor": vikor_result,
        }

        return json.dumps(
            payload,
            default=ExportService._json_default,
            indent=2,
        ).encode("utf-8")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _require_session(session_id: str) -> None:
        if not session_store.session_exists(session_id):
            raise ValueError(
                f"Session '{session_id}' not found or expired. "
                f"Call /api/upload and complete the pipeline first."
            )

    @staticmethod
    def _require(session_id: str, key: str, hint: str) -> Any:
        value = session_store.get(session_id, key)
        if value is None:
            raise ValueError(
                f"Cannot build export: session is missing '{key}'. {hint}"
            )
        return value

    @staticmethod
    def _json_default(obj: Any) -> Any:
        """
        numpy types that pandas / numpy leak into stored dicts are not
        JSON-serializable by default. Coerce them to plain Python types.
        """
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        raise TypeError(f"Object of type {type(obj)} is not JSON serializable")

    @staticmethod
    def _add_excel_table(worksheet, df: pd.DataFrame, table_name: str) -> None:
        """
        Wrap the A1:<last_cell> range of a written DataFrame as a real
        Excel Table so Power BI's Navigator surfaces it with the blue
        table icon instead of the plain sheet icon.

        Table names must be unique per workbook and must not contain
        spaces -- openpyxl will raise on either violation.
        """
        if df.empty:
            # Excel Tables require at least one data row; skip silently.
            return

        n_rows = len(df) + 1        # +1 for the header row
        n_cols = len(df.columns)
        last_col = get_column_letter(n_cols)

        table = Table(
            displayName=table_name,
            ref=f"A1:{last_col}{n_rows}",
        )
        table.tableStyleInfo = TableStyleInfo(
            name="TableStyleLight9",
            showFirstColumn=False,
            showLastColumn=False,
            showRowStripes=True,
            showColumnStripes=False,
        )
        worksheet.add_table(table)

    # ------------------------------------------------------------------
    # DataFrame builders
    # ------------------------------------------------------------------

    @staticmethod
    def _build_dim_cluster(
        clustering_result: Dict[str, Any],
        vikor_result: Dict[str, Any],
    ) -> pd.DataFrame:
        """
        One row per cluster. Anchors every fact table by cluster_index.
        """
        winning_model = clustering_result["winning_model"]
        centroids_raw = clustering_result["centroids_raw"]
        n_clusters = len(centroids_raw)

        # Count customers per cluster using the winning model's labels.
        detail_key = "rfm_details" if winning_model == "RFM" else "lrfm_details"
        labels = (clustering_result.get(detail_key) or {}).get("labels") or []
        cluster_counts = Counter(int(lbl) for lbl in labels)

        feature_names = (
            ["Recency", "Frequency", "Monetary"]
            if winning_model == "RFM"
            else ["Length", "Recency", "Frequency", "Monetary"]
        )

        # Index vikor_evaluations by cluster_index for quick lookup.
        evaluations_by_index = {
            int(e["cluster_index"]): e
            for e in vikor_result.get("cluster_evaluations", [])
        }

        rows: List[Dict[str, Any]] = []
        for idx in range(n_clusters):
            centroid_raw = centroids_raw[idx]
            evaluation = evaluations_by_index.get(idx, {})
            sensitivity = evaluation.get("sensitivity_analysis", {})

            row: Dict[str, Any] = {
                "cluster_index": idx,
                "winning_model": winning_model,
                "n_customers": int(cluster_counts.get(idx, 0)),
                "trs_full_percent": sensitivity.get("trs_full_percent"),
                "trs_unique_percent": sensitivity.get("trs_unique_percent"),
            }
            for name, value in zip(feature_names, centroid_raw):
                row[f"centroid_{name.lower()}"] = float(value)
            rows.append(row)

        return pd.DataFrame(rows)

    @staticmethod
    def _build_dim_alternative(vikor_result: Dict[str, Any]) -> pd.DataFrame:
        """
        One row per marketing strategy. Anchors every fact table by
        alternative_index.

        Strategy labels are taken from the stored ranking entries if
        vikor_service populated `alternative_label`; otherwise they
        fall back to the literature default in metadata_repo.
        """
        evaluations = vikor_result.get("cluster_evaluations", [])

        n_alternatives = 0
        labels: List[Optional[str]] = []

        if evaluations:
            first_ranking = evaluations[0].get("recommended_ranking", [])
            n_alternatives = len(first_ranking)
            labels = [None] * n_alternatives
            for item in first_ranking:
                alt_idx = item.get("alternative_index")
                alt_lbl = item.get("alternative_label")
                if (
                    alt_idx is not None
                    and alt_lbl is not None
                    and 0 <= int(alt_idx) < n_alternatives
                ):
                    labels[int(alt_idx)] = alt_lbl

        if n_alternatives == 0:
            n_alternatives = len(metadata_repo.VIKOR_STRATEGY_LABELS)
            labels = [None] * n_alternatives

        for i in range(n_alternatives):
            if labels[i] is None:
                if i < len(metadata_repo.VIKOR_STRATEGY_LABELS):
                    labels[i] = metadata_repo.VIKOR_STRATEGY_LABELS[i]
                else:
                    labels[i] = f"Alternative_{i}"

        return pd.DataFrame({
            "alternative_index": list(range(n_alternatives)),
            "strategy_label": labels,
        })

    @staticmethod
    def _build_vikor_rankings(vikor_result: Dict[str, Any]) -> pd.DataFrame:
        rows: List[Dict[str, Any]] = []
        for evaluation in vikor_result.get("cluster_evaluations", []):
            cluster_index = int(evaluation["cluster_index"])
            for item in evaluation.get("recommended_ranking", []):
                rows.append({
                    "cluster_index": cluster_index,
                    "alternative_index": int(item["alternative_index"]),
                    "rank": int(item["rank"]),
                    "Q_modified": (
                        float(item["Q"])
                        if item.get("Q") is not None else None
                    ),
                    "is_valid_compromise": bool(
                        item.get("is_valid_compromise", False)
                    ),
                })
        return pd.DataFrame(rows)

    @staticmethod
    def _build_vikor_distances(vikor_result: Dict[str, Any]) -> pd.DataFrame:
        rows: List[Dict[str, Any]] = []
        for evaluation in vikor_result.get("cluster_evaluations", []):
            cluster_index = int(evaluation["cluster_index"])
            for alt_idx, dist in enumerate(evaluation.get("strategy_distances", [])):
                rows.append({
                    "cluster_index": cluster_index,
                    "alternative_index": int(alt_idx),
                    "D_norm": float(dist),
                })
        return pd.DataFrame(rows)

    @staticmethod
    def _build_sensitivity_grid(
        session_id: str,
        vikor_result: Dict[str, Any],
    ) -> pd.DataFrame:
        """
        Flattens the 121 (v, beta) scenarios from each cluster's
        stability_report into one long fact table.
        """
        rows: List[Dict[str, Any]] = []
        for evaluation in vikor_result.get("cluster_evaluations", []):
            cluster_index = int(evaluation["cluster_index"])
            report = session_store.get(
                session_id, f"stability_report:cluster_{cluster_index}"
            )
            if not report:
                continue
            for scenario in report.get("scenarios", []):
                ranking = scenario.get("ranking", [])
                rows.append({
                    "cluster_index": cluster_index,
                    "v": float(scenario["v"]),
                    "beta": float(scenario["beta"]),
                    "top_rank_alternative": (
                        int(ranking[0]) if ranking else None
                    ),
                    "spearman_rho": float(scenario["spearman_rho"]),
                    "top_stable": bool(scenario["top_stable"]),
                })
        return pd.DataFrame(rows)

    @staticmethod
    def _build_fahp_weights(fahp_result: Dict[str, Any]) -> pd.DataFrame:
        """
        Leaf-criterion weights from the FAHP hierarchy. Order is taken
        from criteria_labels if present, matching what VIKOR consumed.
        """
        weights_dict = fahp_result.get("weights_dict", {}) or {}
        criteria_labels = fahp_result.get("criteria_labels", []) or []

        if criteria_labels:
            rows = [
                {
                    "criteria_label": lbl,
                    "weight": float(weights_dict.get(lbl, 0.0)),
                }
                for lbl in criteria_labels
            ]
        else:
            rows = [
                {"criteria_label": lbl, "weight": float(w)}
                for lbl, w in weights_dict.items()
            ]
        return pd.DataFrame(rows)