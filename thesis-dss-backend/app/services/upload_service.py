"""
Orchestrates ingestion of a person's raw transaction file (CSV or Excel)
into a fresh session.
 
This module is DELIBERATELY thin on cleaning: `removed_invalid_records()`,
`remove_duplicates()`, and the IQR capping pipeline (all in
app/core/preprocessing/data_cleaning.py) are already called internally by
ClusteringService.execute_pipeline() (see app/services/clustering_service.py).
Duplicating that cleaning here would mean the same rows get cleaned twice,
against two different config choices, silently -- so upload_service's job
stops at: "parse the file into row dicts, confirm the three required
columns exist, and hand raw records to the session." Cleaning happens once,
downstream, in ClusteringService.
 
Per project_folder_structure.md: services/ knows about HTTP-adjacent
concerns (file bytes, filenames) and orchestration; it does NOT contain
algorithm logic -- data_cleaning.py in core/ owns that.
"""
from typing import List, Dict, Any, Tuple, Optional
import io
import pandas as pd

SUPPORTED_EXTENSIONS = {".csv", ".xls", ".xlsx"}


class UploadService:
    @staticmethod
    def _read_transaction_file(file_bytes: bytes, filename: str) -> pd.DataFrame:
        ext = UploadService._get_extension(filename)
        if ext not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type '{ext}. Supported: {SUPPORTED_EXTENSIONS}'"
            )

        try:
            if ext == ".csv":
                df = pd.read_csv(io.BytesIO(file_bytes))
            else:
                df = pd.read_excel(io.BytesIO(file_bytes))
        except Exception as e:
            raise ValueError(
                f"Failed to parse {filename} as {ext}. Check that the file is a valid, "
                f"non-corrupt {ext} file and that it has a header row."
            ) from e

        if df.shape[0] == 0:
            raise ValueError(
                f"{filename} parsed successfully but contains 0 data rows "
                "(header only or empty file)."
            )
        return df

    @staticmethod
    def _build_summary(df: pd.DataFrame) -> dict:
        df = df.astype(object).where(pd.notnull(df), None)
        records = df.to_dict(orient="records")
        return {
            "n_rows": len(records),
            "n_columns": len(df.columns),
            "columns": list(df.columns),
            "preview": records[:5],
        }

    @staticmethod
    def preview_transaction_file(file_bytes: bytes, filename: str) -> dict:
        """Read column headers and a small preview before the user maps fields."""
        df = UploadService._read_transaction_file(file_bytes, filename)
        return UploadService._build_summary(df)

    @staticmethod
    def parse_transaction_file(
		file_bytes: bytes,
		filename: str,
		customer_id_field: str,
		date_field: str,
		amount_field: str,
        transaction_id_field: Optional[str] = None,
	) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """
        Parse an uploaded CSV/Excel file into a list of row-dicts
        (the shape every core/preprocessing function expects), and a
        summary dict describing what was ingested.
 
        Parameters
        ----------
        file_bytes : bytes
            Raw uploaded file content.
        filename : str
            Original filename, used only to pick a parser (.csv vs .xlsx).
        customer_id_field, date_field, amount_field : str
            Column names the person says correspond to customer ID,
            transaction date, and transaction amount. These are NOT
            hardcoded -- different transaction exports use different
            column names -- so the frontend must collect them (e.g. via
            a column-mapping step after a raw preview) and pass them
            through here.
 
        Returns
        -------
        records : list[dict]
            One dict per row, ready to hand to
            ClusteringService.execute_pipeline(records, customer_id_field,
            date_field, amount_field).
        summary : dict
            {
              "n_rows": int,
              "n_columns": int,
              "columns": list[str],
              "preview": list[dict]   # first 5 rows, for a frontend preview table
            }
 
        Raises
        ------
        ValueError
            - Unsupported file extension.
            - File can't be parsed (corrupt, wrong delimiter, wrong sheet, etc.).
            - customer_id_field / date_field / amount_field not found among
              the actual columns -- checked HERE, not left for
              feature_extraction.py to discover mid-pipeline three stages
              later as a cryptic KeyError.
            - Zero data rows after parsing.
        """
        df = UploadService._read_transaction_file(file_bytes, filename)
        
        required = {
			"customer_id_field": customer_id_field,
			"date_field": date_field,
			"amount_field": amount_field,
		}
        
        if transaction_id_field:
            required["transaction_id_field"] = transaction_id_field
            
        missing = [
			(role, name) for role, name in required.items() if name not in df.columns
		]
        if missing:
            missing_decs = ", ".join(f"{role}='{name}'" for role, name in missing)
            raise ValueError(
				f"Column mapping does not match the uploaded file."
				f" Missing: {missing_decs}. Actual columns: {list(df.columns)}"
			)
        
        summary = UploadService._build_summary(df)
        records = df.astype(object).where(pd.notnull(df), None).to_dict(orient="records")
        return records, summary
    
    @staticmethod
    def _get_extension(filename: str) -> str:
        idx = filename.rfind(".")
        if idx == -1:
            return ""
        return filename[idx:].lower()