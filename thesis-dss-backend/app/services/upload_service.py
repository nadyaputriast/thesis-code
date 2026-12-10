"""
Ingestion: parse a transaction file (CSV/Excel) exactly once, profile it,
and build the records the clustering pipeline consumes.

Division of labour
------------------
* upload_service (here) = I/O and structural validation: can we read the
  file, do the mapped columns exist, how many values actually parse.
* app/core/preprocessing/ = the analytical rules (cleaning, aggregation,
  transformation). Not duplicated here.

The file is parsed once during `inspect_file()` and kept in the staging
store. `build_session_payload()` then reuses that DataFrame, so the browser
does not upload the same 50 MB twice and the server does not parse it twice.
"""

import io
import math
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from app.config import settings
from app.core.preprocessing.date_parsing import (
    DATE_FORMATS,
    detect_date_format,
    parse_date,
)
from app.db.staging_store import StagedUpload, staging_store

SUPPORTED_EXTENSIONS = {".csv", ".xls", ".xlsx"}
_SNIFF_DELIMITERS = (",", ";", "\t", "|")

# Header aliases used for server-side column suggestions. Normalized:
# lowercase, alphanumerics only.
_COLUMN_ALIASES = {
    "customer_id_field": (
        "customerid", "clientid", "accountid", "userid", "customer",
        "customercode", "customerkey", "memberid", "cif", "norekening",
    ),
    "date_field": (
        "transactiondate", "date", "txndate", "transactiondatetime",
        "trxdate", "tanggal", "tanggaltransaksi", "datetime", "time",
    ),
    "amount_field": (
        "transactionamount", "amount", "transactionvalue", "amountspent",
        "nominal", "totalamount", "trxamount", "value", "debit", "credit",
    ),
    "transaction_id_field": (
        "transactionid", "transactionnumber", "txnid", "txnumber",
        "invoiceid", "invoiceno", "referenceid", "reference", "trxid",
    ),
    "transaction_type_field": (
        "transactiontype", "trxtype", "transactioncategory", "type",
        "jenistransaksi", "jenistransaction", "tipetransaksi",
        "transactionkind", "jenis",
    ),
}

_PROFILE_SAMPLE_ROWS = 500
# Above this many distinct values a "transaction type" column is free text
# (invoice ids, descriptions), so it is not offered as a type filter.
_MAX_TYPE_VALUES = 20


def _normalize_column_name(name: str) -> str:
    return "".join(ch for ch in name.lower() if ch.isalnum())


def _json_safe(value: Any) -> Any:
    """Convert pandas/numpy scalars into something FastAPI can serialize."""
    if value is None:
        return None
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return pd.Timestamp(value).isoformat()
    if isinstance(value, np.generic):
        value = value.item()
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        # pd.isna on a non-scalar raises or returns an array; let it through.
        pass
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


class UploadService:
    # ------------------------------------------------------------------
    # Reading
    # ------------------------------------------------------------------

    @staticmethod
    def _get_extension(filename: str) -> str:
        return os.path.splitext(os.path.basename(filename or ""))[1].lower()

    @staticmethod
    def _sniff_delimiter(file_bytes: bytes) -> str:
        header_line = file_bytes.split(b"\n", 1)[0][:65536].decode(
            "utf-8", errors="replace"
        )
        best = ","
        best_count = -1
        for delimiter in _SNIFF_DELIMITERS:
            count = header_line.count(delimiter)
            if count > best_count:
                best, best_count = delimiter, count
        return best

    @staticmethod
    def _read_csv(file_bytes: bytes) -> pd.DataFrame:
        delimiter = UploadService._sniff_delimiter(file_bytes)
        last_error: Optional[Exception] = None

        for encoding in ("utf-8-sig", "latin-1"):
            try:
                return pd.read_csv(
                    io.BytesIO(file_bytes),
                    sep=delimiter,
                    encoding=encoding,
                    low_memory=False,
                )
            except UnicodeDecodeError as exc:
                last_error = exc
                continue
            except Exception as exc:  # noqa: BLE001 - re-raised with context
                raise ValueError(
                    f"Failed to parse the CSV (delimiter '{delimiter}'). "
                    f"The file may be corrupt or contain inconsistent column counts. "
                    f"Underlying error: {exc}"
                ) from exc

        raise ValueError(
            f"Failed to decode the CSV file: {last_error}. "
            f"Save it as UTF-8 and try again."
        )

    @staticmethod
    def _read_transaction_file(
        file_bytes: bytes, filename: str
    ) -> Tuple[pd.DataFrame, List[str]]:
        """
        Parse bytes into a DataFrame. Returns (df, warnings).

        Raises ValueError for anything the user can fix (bad extension,
        corrupt file, empty file, too many rows).
        """
        ext = UploadService._get_extension(filename)
        if ext not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type '{ext or '(none)'}'. "
                f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}."
            )

        warnings: List[str] = []

        if ext == ".csv":
            df = UploadService._read_csv(file_bytes)
        else:
            try:
                with pd.ExcelFile(io.BytesIO(file_bytes)) as workbook:
                    sheet_names = list(workbook.sheet_names)
                    df = pd.read_excel(workbook, sheet_name=0)
                if len(sheet_names) > 1:
                    warnings.append(
                        f"Workbook memiliki {len(sheet_names)} sheet; hanya "
                        f"sheet pertama ('{sheet_names[0]}') yang dibaca."
                    )
            except Exception as exc:  # noqa: BLE001 - re-raised with context
                raise ValueError(
                    f"Failed to parse {filename} as an Excel workbook. Check "
                    f"that the file is valid and not password-protected. "
                    f"Underlying error: {exc}"
                ) from exc

        if df.shape[0] == 0:
            raise ValueError(
                f"{filename} parsed successfully but contains 0 data rows "
                "(header only or empty file)."
            )

        if df.shape[0] > settings.MAX_UPLOAD_ROWS:
            raise ValueError(
                f"The file has {df.shape[0]:,} rows, which exceeds the "
                f"{settings.MAX_UPLOAD_ROWS:,}-row limit. Split the file by "
                f"period and analyse the segments separately, or raise "
                f"MAX_UPLOAD_ROWS on the server."
            )

        # Headers with stray whitespace are a classic cause of "column not
        # found" mapping errors; normalize them once, here.
        original_columns = list(df.columns)
        stripped = [str(c).strip() for c in original_columns]
        if stripped != [str(c) for c in original_columns]:
            warnings.append(
                "Spasi di awal/akhir header kolom telah dihapus."
            )
        df.columns = stripped

        if df.columns.duplicated().any():
            duplicates = sorted(set(df.columns[df.columns.duplicated()]))
            raise ValueError(
                f"Duplicate column names after trimming whitespace: {duplicates}. "
                f"Rename them in the source file so the mapping is unambiguous."
            )

        return df, warnings

    # ------------------------------------------------------------------
    # Profiling / suggestions
    # ------------------------------------------------------------------

    @staticmethod
    def _column_profile(series: pd.Series) -> Dict[str, Any]:
        sample = series.head(_PROFILE_SAMPLE_ROWS)
        non_null = int(sample.notna().sum())
        sample_size = int(len(sample))

        looks_like = "text"
        parse_rate = 0.0

        if pd.api.types.is_numeric_dtype(series):
            looks_like = "number"
            parse_rate = 1.0
        elif pd.api.types.is_datetime64_any_dtype(series):
            looks_like = "date"
            parse_rate = 1.0
        else:
            date_detection = detect_date_format(sample.tolist())
            if date_detection["format"] and date_detection["parse_rate"] >= 0.9:
                looks_like = "date"
                parse_rate = date_detection["parse_rate"]
            else:
                numeric_hits = 0
                for value in sample.tolist():
                    if value is None or (isinstance(value, float) and math.isnan(value)):
                        continue
                    try:
                        if math.isfinite(float(value)):
                            numeric_hits += 1
                    except (TypeError, ValueError):
                        continue
                if sample_size and numeric_hits / max(non_null, 1) >= 0.9:
                    looks_like = "number"
                    parse_rate = numeric_hits / max(non_null, 1)

        raw_values = [v for v in sample.tolist() if v is not None][:3]

        return {
            "name": str(series.name),
            "dtype": str(series.dtype),
            "sample_size": sample_size,
            "non_null": non_null,
            "null_percent": round(
                100.0 * (sample_size - non_null) / sample_size, 2
            ) if sample_size else 0.0,
            "unique": int(sample.nunique(dropna=True)),
            "looks_like": looks_like,
            "parse_rate": round(float(parse_rate), 4),
            "sample_values": [str(_json_safe(v)) for v in raw_values],
        }

    @staticmethod
    def _suggest_mapping(df: pd.DataFrame, profiles: List[dict]) -> Dict[str, Optional[str]]:
        columns = [str(c) for c in df.columns]
        normalized = {column: _normalize_column_name(column) for column in columns}
        suggestions: Dict[str, Optional[str]] = {}

        for role, aliases in _COLUMN_ALIASES.items():
            match = next(
                (column for column in columns if normalized[column] in aliases),
                None,
            )
            suggestions[role] = match

        if suggestions["date_field"] is None:
            suggestions["date_field"] = next(
                (
                    column
                    for column, profile in zip(columns, profiles)
                    if profile["looks_like"] == "date"
                ),
                None,
            )

        if suggestions["amount_field"] is None:
            # Prefer a numeric column with mostly positive values, and
            # avoid reusing the customer id column.
            preferred = [
                (column, profile)
                for column, profile in zip(columns, profiles)
                if profile["looks_like"] == "number"
                and column not in {suggestions["customer_id_field"], suggestions["date_field"]}
            ]
            if preferred:
                preferred.sort(
                    key=lambda item: (
                        "amount" in _normalize_column_name(item[0]),
                        item[1]["unique"],
                    ),
                    reverse=True,
                )
                suggestions["amount_field"] = preferred[0][0]

        return suggestions

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @staticmethod
    def inspect_file(
        file_bytes: bytes,
        filename: str,
        company_id: int,
    ) -> dict:
        """
        Parse + profile the upload and stage it. Returns everything the
        mapping UI needs in ONE round trip: columns, preview, per-column
        quality, suggested mapping and warnings.
        """
        df, warnings = UploadService._read_transaction_file(file_bytes, filename)

        columns = [str(c) for c in df.columns]
        profiles = [UploadService._column_profile(df[column]) for column in columns]
        suggestions = UploadService._suggest_mapping(df, profiles)

        date_detection: Dict[str, Any] = {
            "format": None,
            "parse_rate": 0.0,
            "ambiguous": False,
            "sample_size": 0,
        }
        if suggestions.get("date_field"):
            date_detection = detect_date_format(
                df[suggestions["date_field"]].head(_PROFILE_SAMPLE_ROWS).tolist()
            )
            if date_detection["ambiguous"]:
                warnings.append(
                    f"Nilai pada '{suggestions['date_field']}' dapat dibaca "
                    f"sebagai DD/MM/YYYY atau MM/DD/YYYY (semua hari bernilai "
                    f"12 atau kurang). Format DD/MM/YYYY diasumsikan — "
                    f"konfirmasi format di bawah."
                )
            elif date_detection["format"] and date_detection["parse_rate"] < 0.9:
                warnings.append(
                    f"Hanya {date_detection['parse_rate']:.0%} nilai pada "
                    f"'{suggestions['date_field']}' yang terlihat seperti tanggal."
                )

        # Distinct values of the detected type column, so the mapping screen can
        # ask "which transaction type counts as spending?" instead of making the
        # user type it blind. A column with too many distinct values is free
        # text, not a transaction type, so the suggestion is withdrawn instead of
        # guessed at.
        type_values: List[str] = []
        suggested_type = suggestions.get("transaction_type_field")
        if suggested_type:
            labels = df[suggested_type].dropna().astype(str).str.strip()
            distinct = labels[labels != ""].value_counts()
            if 0 < len(distinct) <= _MAX_TYPE_VALUES:
                type_values = [str(value) for value in distinct.index]
            else:
                suggestions["transaction_type_field"] = None

        staging_id = staging_store.put(
            company_id=company_id, df=df, filename=os.path.basename(filename or "upload")
        )

        preview_df = df.head(5)
        preview = [
            {column: _json_safe(row[column]) for column in columns}
            for _, row in preview_df.iterrows()
        ]

        return {
            "staging_id": staging_id,
            "filename": os.path.basename(filename or "upload"),
            "n_rows": int(df.shape[0]),
            "n_columns": int(df.shape[1]),
            "columns": columns,
            "preview": preview,
            "column_profiles": profiles,
            "suggested_mapping": suggestions,
            "transaction_type_values": type_values,
            "date_format_detected": date_detection["format"],
            "date_format_ambiguous": bool(date_detection["ambiguous"]),
            "supported_date_formats": ["auto", *DATE_FORMATS.keys()],
            "warnings": warnings,
        }

    @staticmethod
    def build_session_payload(
        staged: StagedUpload,
        customer_id_field: str,
        date_field: str,
        amount_field: str,
        transaction_id_field: Optional[str] = None,
        date_format: Optional[str] = None,
        transaction_type_field: Optional[str] = None,
        transaction_type_values: Optional[List[str]] = None,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any], Dict[str, Any], List[str]]:
        """
        Validate the mapping against the staged DataFrame and build the
        records that go into the session.

        Returns (records, summary, quality, warnings).

        Only the mapped columns are kept, in their RAW form -- cleaning and
        parsing stay in the pipeline so the cleaning report reflects exactly
        what was dropped and why (and can be re-run reproducibly).

        `transaction_type_field` / `transaction_type_values` are the row
        selection: the pipeline keeps only rows whose type matches, exactly like
        the notebook's `df[df["Transaction Type"] == "Purchase"]`. The values
        default to settings.TRANSACTION_TYPE_VALUES when a field is mapped.
        """
        df = staged.df
        columns = [str(c) for c in df.columns]

        mapping = {
            "customer_id_field": customer_id_field,
            "date_field": date_field,
            "amount_field": amount_field,
            "transaction_id_field": transaction_id_field,
            "transaction_type_field": transaction_type_field,
        }

        missing = [
            (role, name) for role, name in mapping.items() if name and name not in columns
        ]
        if missing:
            detail = ", ".join(f"{role}='{name}'" for role, name in missing)
            raise ValueError(
                f"Column mapping does not match the uploaded file. Missing: "
                f"{detail}. Available columns: {columns}."
            )

        required = [customer_id_field, date_field, amount_field]
        if len(set(required)) != 3:
            raise ValueError(
                "Customer ID, transaction date and transaction amount must be "
                "three different columns."
            )

        # Reusing one of the required columns as the transaction ID would make
        # deduplication collapse every per-customer transaction that shares a
        # date or amount -- silent data loss that later shows up as impossible
        # clusters. Reject it here instead.
        if transaction_id_field and transaction_id_field in required:
            raise ValueError(
                "The transaction ID column must be different from the customer "
                "ID, transaction date and transaction amount columns."
            )

        # The type filter is a categorical row selector; pointing it at a
        # measured column (amount/date/customer) would silently delete nearly
        # every row.
        if transaction_type_field and transaction_type_field in required:
            raise ValueError(
                "The transaction type column must be different from the customer "
                "ID, transaction date and transaction amount columns."
            )
        if transaction_type_field and transaction_type_field == transaction_id_field:
            raise ValueError(
                "The transaction type column must be different from the "
                "transaction ID column."
            )
        if transaction_type_field and not transaction_type_field.strip():
            transaction_type_field = None

        resolved_type_values = [
            str(value).strip()
            for value in (transaction_type_values or settings.TRANSACTION_TYPE_VALUES)
            if str(value).strip()
        ]
        if transaction_type_field and not resolved_type_values:
            raise ValueError(
                "A transaction type column was mapped but no value was chosen. "
                "Pick at least one value (e.g. 'Purchase')."
            )

        warnings: List[str] = []
        sample = df.head(_PROFILE_SAMPLE_ROWS)

        # -- Pre-flight quality: how much of the mapped data will survive?
        date_ok = 0
        date_total = 0
        for value in sample[date_field].tolist():
            if value is None or (isinstance(value, float) and math.isnan(value)):
                continue
            date_total += 1
            try:
                parse_date(value, date_format=date_format)
                date_ok += 1
            except (ValueError, TypeError):
                continue
        date_parse_rate = date_ok / date_total if date_total else 0.0

        amount_ok = 0
        amount_total = 0
        for value in sample[amount_field].tolist():
            if value is None or (isinstance(value, float) and math.isnan(value)):
                continue
            amount_total += 1
            try:
                parsed_amount = float(value)
                if math.isfinite(parsed_amount) and parsed_amount > 0:
                    amount_ok += 1
            except (TypeError, ValueError):
                continue
        amount_valid_rate = amount_ok / amount_total if amount_total else 0.0

        customer_count = int(sample[customer_id_field].nunique(dropna=True))

        if date_parse_rate == 0.0:
            raise ValueError(
                f"No value in '{date_field}' could be parsed as a date with "
                f"the selected format ({date_format or 'auto'}). Pick the "
                f"correct date format on the upload screen."
            )
        if amount_valid_rate == 0.0:
            raise ValueError(
                f"No value in '{amount_field}' is a positive number. Pick the "
                f"correct amount column, or clean the file before uploading."
            )

        if date_parse_rate < 0.95:
            warnings.append(
                f"{100 * (1 - date_parse_rate):.1f}% nilai sampel '{date_field}' "
                f"bukan tanggal valid dan akan dibuang saat pembersihan."
            )
        if amount_valid_rate < 0.95:
            warnings.append(
                f"{100 * (1 - amount_valid_rate):.1f}% nilai sampel '{amount_field}' "
                f"bukan bilangan positif dan akan dibuang saat pembersihan."
            )
        if customer_count < 10:
            warnings.append(
                f"Hanya {customer_count} pelanggan berbeda yang muncul pada "
                f"{len(sample)} baris pertama. Secara keseluruhan minimal 10 "
                f"pelanggan diperlukan."
            )

        if transaction_type_field:
            type_sample = sample[transaction_type_field].dropna().astype(str).str.strip()
            present = {value.casefold() for value in type_sample.unique()}
            matched = [v for v in resolved_type_values if v.casefold() in present]
            if not matched:
                warnings.append(
                    f"Tidak ada baris dengan '{transaction_type_field}' bernilai "
                    f"{', '.join(resolved_type_values)} pada "
                    f"{len(sample)} baris pertama. Periksa kembali kolom dan nilai "
                    f"tipe transaksi yang dipilih."
                )

        keep_columns = list(required)
        if transaction_id_field:
            keep_columns.append(transaction_id_field)
        # The type column has to reach the pipeline: the row selection happens
        # there, so the report can show how many rows it excluded.
        if transaction_type_field and transaction_type_field not in keep_columns:
            keep_columns.append(transaction_type_field)

        # When no transaction ID exists, duplicate detection falls back to
        # "identical in every original column" -- so the extra columns have
        # to survive ingestion, otherwise distinct transactions that share
        # customer/date/amount would be collapsed.
        if not transaction_id_field:
            keep_columns = columns

        records = df[keep_columns].to_dict(orient="records")

        summary = {
            "n_rows": int(df.shape[0]),
            "n_columns": int(df.shape[1]),
            "columns": columns,
            "preview": [
                {column: _json_safe(row[column]) for column in columns}
                for _, row in df.head(5).iterrows()
            ],
            "filename": staged.filename,
            "field_mapping": {
                **mapping,
                "date_format": date_format,
                "transaction_type_values": resolved_type_values
                if transaction_type_field
                else [],
            },
            "quality": {
                "date_parse_rate": round(date_parse_rate, 4),
                "amount_valid_rate": round(amount_valid_rate, 4),
                "distinct_customers_in_sample": customer_count,
                "sample_rows": int(len(sample)),
                "kept_columns": keep_columns,
            },
            "warnings": warnings,
        }

        return records, summary, summary["quality"], warnings

    @staticmethod
    def parse_transaction_file(
        file_bytes: bytes,
        filename: str,
        customer_id_field: str,
        date_field: str,
        amount_field: str,
        transaction_id_field: Optional[str] = None,
        date_format: Optional[str] = None,
        company_id: int = 0,
        transaction_type_field: Optional[str] = None,
        transaction_type_values: Optional[List[str]] = None,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """
        Legacy single-shot path (file bytes in, records out). Kept for
        callers/tests that do not use the staging flow.
        """
        df, warnings = UploadService._read_transaction_file(file_bytes, filename)
        staging_id = staging_store.put(company_id=company_id, df=df, filename=filename)
        staged = staging_store.pop(staging_id, company_id)
        if staged is None:  # pragma: no cover - only on an eviction race
            raise ValueError("Upload staging expired before it could be read. Try again.")

        records, summary, _, build_warnings = UploadService.build_session_payload(
            staged,
            customer_id_field=customer_id_field,
            date_field=date_field,
            amount_field=amount_field,
            transaction_id_field=transaction_id_field,
            date_format=date_format,
            transaction_type_field=transaction_type_field,
            transaction_type_values=transaction_type_values,
        )
        summary["warnings"] = [*warnings, *build_warnings]
        return records, summary
