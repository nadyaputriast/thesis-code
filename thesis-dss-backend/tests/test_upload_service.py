"""Upload parsing, profiling and mapping validation (app/services/upload_service.py)."""

import io

import pandas as pd
import pytest

from app.config import settings
from app.db.staging_store import staging_store
from app.services.upload_service import UploadService

HEADER = "Transaction ID,Customer ID,Transaction Date,Transaction Amount"
ROWS = "\n".join(
    [
        "T1,C1,2025-01-02,100.50",
        "T2,C2,2025-01-03,220.00",
        "T3,C1,2025-02-04,75.25",
        "T4,C3,2025-02-05,310.00",
        "T5,C4,2025-03-06,55.10",
        "T6,C5,2025-03-07,410.75",
    ]
)
GOOD_CSV = f"{HEADER}\n{ROWS}\n".encode("utf-8")


def _staged(df: pd.DataFrame, filename: str = "upload.csv", company_id: int = 1):
    staging_id = staging_store.put(company_id=company_id, df=df, filename=filename)
    staged = staging_store.peek(staging_id, company_id)
    assert staged is not None
    return staged


# ----------------------------------------------------------------- reading

@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("data.CSV", ".csv"),
        ("data.xlsx", ".xlsx"),
        ("C:/tmp/data.xls", ".xls"),
        ("no_extension", ""),
        ("", ""),
        (None, ""),
    ],
)
def test_get_extension(filename, expected):
    assert UploadService._get_extension(filename) == expected


@pytest.mark.parametrize(
    ("payload", "delimiter"),
    [
        (b"a,b\n1,2", ","),
        (b"a;b;c\n1;2;3", ";"),
        (b"a\tb\tc\n1\t2\t3", "\t"),
        (b"a|b|c\n1|2|3", "|"),
        (b"single\n1", ","),
    ],
)
def test_sniff_delimiter(payload, delimiter):
    assert UploadService._sniff_delimiter(payload) == delimiter


def test_read_csv_handles_bom_and_latin1():
    bom = "\ufeffa,b\n1,2\n".encode("utf-8")
    df = UploadService._read_csv(bom)
    assert list(df.columns) == ["a", "b"]

    latin1 = "a,b\ncaf\xe9,1\n".encode("latin-1")
    df = UploadService._read_csv(latin1)
    assert df.iloc[0]["a"] == "caf\xe9"


def test_read_transaction_file_rejects_unsupported_extension():
    with pytest.raises(ValueError, match="Unsupported file type"):
        UploadService._read_transaction_file(b"a,b\n1,2", "data.txt")


def test_read_transaction_file_rejects_zero_data_rows():
    with pytest.raises(ValueError, match="0 data rows"):
        UploadService._read_transaction_file(b"a,b\n", "empty.csv")


def test_read_transaction_file_enforces_row_limit(monkeypatch):
    monkeypatch.setattr(settings, "MAX_UPLOAD_ROWS", 2)
    payload = b"a,b\n1,2\n3,4\n5,6\n"
    with pytest.raises(ValueError, match="exceeds the 2-row limit"):
        UploadService._read_transaction_file(payload, "big.csv")


def test_read_transaction_file_strips_header_whitespace_with_warning():
    df, warnings = UploadService._read_transaction_file(
        b" a , b \n1,2\n", "padded.csv"
    )
    assert list(df.columns) == ["a", "b"]
    assert any("Spasi" in warning for warning in warnings)


def test_read_transaction_file_rejects_columns_that_duplicate_after_trim():
    with pytest.raises(ValueError, match="Duplicate column names"):
        UploadService._read_transaction_file(b"a, a \n1,2\n", "dup.csv")


def test_read_transaction_file_reads_first_excel_sheet_and_warns():
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        pd.DataFrame({"a": [1, 2]}).to_excel(writer, sheet_name="first", index=False)
        pd.DataFrame({"b": [3]}).to_excel(writer, sheet_name="second", index=False)

    df, warnings = UploadService._read_transaction_file(
        buffer.getvalue(), "book.xlsx"
    )
    assert list(df.columns) == ["a"]
    assert any("2 sheet" in warning for warning in warnings)


def test_read_transaction_file_wraps_corrupt_excel():
    with pytest.raises(ValueError, match="Failed to parse .*Excel"):
        UploadService._read_transaction_file(b"definitely-not-xlsx", "broken.xlsx")


# ---------------------------------------------------------------- profiling

def test_column_profile_detects_number_date_and_text():
    numbers = UploadService._column_profile(pd.Series([1.0, 2.0, None], name="n"))
    assert numbers["looks_like"] == "number"
    assert numbers["parse_rate"] == 1.0
    assert numbers["null_percent"] == pytest.approx(33.33, abs=0.01)

    dates = UploadService._column_profile(
        pd.Series(["2025-01-01", "2025-02-01"], name="d")
    )
    assert dates["looks_like"] == "date"
    assert dates["parse_rate"] == 1.0

    text = UploadService._column_profile(pd.Series(["abc", "def"], name="t"))
    assert text["looks_like"] == "text"
    assert text["parse_rate"] == 0.0


def test_suggest_mapping_uses_aliases_and_profile_fallbacks():
    df = pd.DataFrame(
        {
            "CIF": ["C1", "C2"],
            "Transaction Date": ["2025-01-01", "2025-01-02"],
            "Transaction Amount": [10.0, 20.0],
        }
    )
    profiles = [
        UploadService._column_profile(df[column]) for column in df.columns
    ]
    suggestions = UploadService._suggest_mapping(df, profiles)

    assert suggestions["customer_id_field"] == "CIF"
    assert suggestions["date_field"] == "Transaction Date"
    assert suggestions["amount_field"] == "Transaction Amount"
    assert suggestions["transaction_id_field"] is None


def test_suggest_mapping_falls_back_to_profile_types():
    df = pd.DataFrame(
        {
            "who": ["C1", "C2"],
            "when": ["2025-01-01", "2025-01-02"],
            "how_much": [10.0, 20.0],
        }
    )
    profiles = [
        UploadService._column_profile(df[column]) for column in df.columns
    ]
    suggestions = UploadService._suggest_mapping(df, profiles)

    assert suggestions["date_field"] == "when"
    assert suggestions["amount_field"] == "how_much"


# ---------------------------------------------------------------- inspect

def test_inspect_file_profiles_previews_and_stages():
    result = UploadService.inspect_file(
        GOOD_CSV, "transactions.csv", company_id=7
    )

    assert result["n_rows"] == 6
    assert result["n_columns"] == 4
    assert result["filename"] == "transactions.csv"
    assert len(result["preview"]) == 5
    assert result["preview"][0]["Customer ID"] == "C1"
    assert result["suggested_mapping"] == {
        "customer_id_field": "Customer ID",
        "date_field": "Transaction Date",
        "amount_field": "Transaction Amount",
        "transaction_id_field": "Transaction ID",
        "transaction_type_field": None,
    }
    assert result["transaction_type_values"] == []
    assert result["date_format_detected"] == "ISO8601"
    assert "auto" in result["supported_date_formats"]

    staged = staging_store.peek(result["staging_id"], 7)
    assert staged is not None
    assert len(staged.df) == 6


def test_inspect_file_flags_ambiguous_day_month_ordering():
    payload = (
        "Transaction ID,Customer ID,Transaction Date,Transaction Amount\n"
        "T1,C1,01/02/2025,10\n"
        "T2,C2,02/03/2025,20\n"
        "T3,C3,03/04/2025,30\n"
    ).encode("utf-8")

    result = UploadService.inspect_file(payload, "ambiguous.csv", company_id=1)

    assert result["date_format_detected"] == "DD/MM/YYYY"
    assert result["date_format_ambiguous"] is True
    assert any("DD/MM/YYYY atau MM/DD/YYYY" in w for w in result["warnings"])


def test_inspect_file_warns_when_detected_format_only_partially_parses():
    payload = (
        "Transaction ID,Customer ID,date,Transaction Amount\n"
        "T1,C1,2025-01-01,10\n"
        "T2,C2,not-a-date,20\n"
    ).encode("utf-8")

    result = UploadService.inspect_file(payload, "partial.csv", company_id=1)

    assert result["date_format_detected"] == "ISO8601"
    assert any("50%" in warning for warning in result["warnings"])


def test_inspect_file_uses_basename_for_filename():
    result = UploadService.inspect_file(
        GOOD_CSV, "C:/Users/someone/transactions.csv", company_id=1
    )
    assert result["filename"] == "transactions.csv"


# -------------------------------------------------------- mapping validation

def _mapping_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "cid": ["C1", "C2", "C3"],
            "date": ["2025-01-01", "2025-01-02", "2025-01-03"],
            "amount": [10.0, 20.0, 30.0],
            "txn": ["T1", "T2", "T3"],
            "branch": ["A", "B", "A"],
        }
    )


def _build(staged, **overrides):
    kwargs = {
        "customer_id_field": "cid",
        "date_field": "date",
        "amount_field": "amount",
        "transaction_id_field": "txn",
    }
    kwargs.update(overrides)
    return UploadService.build_session_payload(staged, **kwargs)


def test_build_session_payload_keeps_only_mapped_columns():
    records, summary, quality, warnings = _build(_staged(_mapping_df()))

    assert len(records) == 3
    assert set(records[0]) == {"cid", "date", "amount", "txn"}
    assert summary["field_mapping"]["customer_id_field"] == "cid"
    assert quality["kept_columns"] == ["cid", "date", "amount", "txn"]
    assert quality["date_parse_rate"] == 1.0
    assert quality["amount_valid_rate"] == 1.0
    assert len(warnings) == 1
    assert "Hanya 3 pelanggan" in warnings[0]


def test_build_session_payload_without_transaction_id_keeps_all_columns():
    records, summary, quality, _ = _build(
        _staged(_mapping_df()), transaction_id_field=None
    )

    # Duplicate detection falls back to the whole row, so extra columns must
    # survive or distinct transactions would collapse.
    assert "branch" in records[0]
    assert quality["kept_columns"] == ["cid", "date", "amount", "txn", "branch"]


def test_build_session_payload_rejects_unknown_columns():
    with pytest.raises(ValueError, match="Missing: customer_id_field='nope'"):
        _build(_staged(_mapping_df()), customer_id_field="nope")


def test_build_session_payload_rejects_reused_required_columns():
    with pytest.raises(ValueError, match="three different columns"):
        _build(_staged(_mapping_df()), date_field="cid")


def test_build_session_payload_rejects_transaction_id_overlapping_required():
    with pytest.raises(ValueError, match="must be different"):
        _build(_staged(_mapping_df()), transaction_id_field="amount")


def test_build_session_payload_rejects_unparseable_dates():
    df = _mapping_df()
    df["date"] = ["garbage", "nope", "still-not-a-date"]
    with pytest.raises(ValueError, match="No value in 'date'"):
        _build(_staged(df))


def test_build_session_payload_rejects_non_positive_amounts():
    df = _mapping_df()
    df["amount"] = [-1.0, 0.0, -5.0]
    with pytest.raises(ValueError, match="No value in 'amount'"):
        _build(_staged(df))


def test_build_session_payload_warns_about_low_quality_sample():
    df = pd.DataFrame(
        {
            "cid": ["C1", "C2", "C3", "C4"],
            "date": ["2025-01-01", "2025-01-02", "bad", "also-bad"],
            "amount": [10.0, 20.0, -1.0, 0.0],
        }
    )
    _, _, quality, warnings = _build(
        _staged(df), transaction_id_field=None
    )

    assert quality["date_parse_rate"] == 0.5
    assert quality["amount_valid_rate"] == 0.5
    assert quality["distinct_customers_in_sample"] == 4
    assert any("bukan tanggal valid" in w for w in warnings)
    assert any("bukan bilangan positif" in w for w in warnings)
    assert any("Hanya 4 pelanggan" in w for w in warnings)


def test_build_session_payload_honours_explicit_date_format():
    df = _mapping_df()
    df["date"] = ["31/01/2025", "01/02/2025", "28/02/2025"]
    records, summary, quality, _ = _build(
        _staged(df), date_format="DD/MM/YYYY"
    )

    assert len(records) == 3
    assert quality["date_parse_rate"] == 1.0
    assert summary["field_mapping"]["date_format"] == "DD/MM/YYYY"


def test_build_session_payload_summary_includes_preview_and_filename():
    _, summary, _, _ = _build(_staged(_mapping_df(), filename="ops.csv"))
    assert summary["filename"] == "ops.csv"
    assert summary["n_rows"] == 3
    assert summary["n_columns"] == 5
    assert len(summary["preview"]) == 3


# ------------------------------------------------- transaction type selection

def _typed_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "cid": ["C1", "C2", "C3", "C4"],
            "date": ["2025-01-01", "2025-01-02", "2025-01-03", "2025-01-04"],
            "amount": [10.0, 20.0, 30.0, 40.0],
            "txn": ["T1", "T2", "T3", "T4"],
            "type": ["Purchase", "Refund", "Purchase", "Withdrawal"],
        }
    )


def test_inspect_file_suggests_and_lists_the_transaction_type_column():
    payload = (
        "Transaction ID,Customer ID,Transaction Date,Transaction Amount,Transaction Type\n"
        "T1,C1,2025-01-01,10,Purchase\n"
        "T2,C2,2025-01-02,20,Refund\n"
        "T3,C3,2025-01-03,30,Purchase\n"
    ).encode("utf-8")

    result = UploadService.inspect_file(payload, "typed.csv", company_id=1)

    assert result["suggested_mapping"]["transaction_type_field"] == "Transaction Type"
    assert result["transaction_type_values"] == ["Purchase", "Refund"]


def test_inspect_file_does_not_suggest_a_free_text_column_as_type():
    payload = (
        "Transaction ID,Customer ID,Transaction Date,Transaction Amount,Type\n"
        + "\n".join(
            f"T{i},C{i},2025-01-01,10,kind-{i}" for i in range(30)
        )
        + "\n"
    ).encode("utf-8")

    result = UploadService.inspect_file(payload, "freetext.csv", company_id=1)

    assert result["suggested_mapping"]["transaction_type_field"] is None
    assert result["transaction_type_values"] == []


def test_build_session_payload_keeps_the_type_column_and_defaults_to_purchase():
    records, summary, quality, _ = _build(
        _staged(_typed_df()), transaction_type_field="type"
    )

    assert "type" in records[0]
    assert "type" in quality["kept_columns"]
    assert summary["field_mapping"]["transaction_type_field"] == "type"
    assert summary["field_mapping"]["transaction_type_values"] == ["Purchase"]


def test_build_session_payload_accepts_explicit_type_values():
    _, summary, _, _ = _build(
        _staged(_typed_df()),
        transaction_type_field="type",
        transaction_type_values=["Purchase", "Refund"],
    )
    assert summary["field_mapping"]["transaction_type_values"] == ["Purchase", "Refund"]


def test_build_session_payload_rejects_type_column_overlapping_required():
    with pytest.raises(ValueError, match="transaction type column must be different"):
        _build(_staged(_typed_df()), transaction_type_field="amount")


def test_build_session_payload_rejects_type_column_equal_to_transaction_id():
    with pytest.raises(ValueError, match="different from the transaction ID"):
        _build(_staged(_typed_df()), transaction_type_field="txn")


def test_build_session_payload_warns_when_no_row_matches_the_type_values():
    _, _, _, warnings = _build(
        _staged(_typed_df()),
        transaction_type_field="type",
        transaction_type_values=["Transfer"],
    )
    assert any("Tidak ada baris" in warning for warning in warnings)


# ------------------------------------------------------------ legacy adapter

def test_parse_transaction_file_reads_builds_and_consumes_staging():
    records, summary = UploadService.parse_transaction_file(
        GOOD_CSV,
        "transactions.csv",
        customer_id_field="Customer ID",
        date_field="Transaction Date",
        amount_field="Transaction Amount",
        transaction_id_field="Transaction ID",
        company_id=1,
    )

    assert len(records) == 6
    assert summary["filename"] == "transactions.csv"
    assert len(summary["warnings"]) == 1
    assert "Hanya 5 pelanggan" in summary["warnings"][0]
    assert len(staging_store._items) == 0


def test_parse_transaction_file_merges_read_and_build_warnings():
    # Padded headers produce a read warning; too few customers produces a
    # build warning. Both must survive into the returned summary.
    payload = (
        " Transaction ID , Customer ID , Transaction Date , Transaction Amount \n"
        "T1,C1,2025-01-01,10\n"
        "T2,C2,2025-01-02,20\n"
    ).encode("utf-8")

    _, summary = UploadService.parse_transaction_file(
        payload,
        "padded.csv",
        customer_id_field="Customer ID",
        date_field="Transaction Date",
        amount_field="Transaction Amount",
        transaction_id_field="Transaction ID",
    )
    assert any("Spasi" in warning for warning in summary["warnings"])
    assert any("Hanya 2 pelanggan" in warning for warning in summary["warnings"])
