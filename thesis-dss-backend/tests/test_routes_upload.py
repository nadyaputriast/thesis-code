"""Upload + session-guard routes (app/api/routes_upload.py)."""

import pandas as pd

from app.api import routes_upload
from app.db.session_store import session_store
from app.db.staging_store import staging_store

CSV = (
    "Transaction ID,Customer ID,Transaction Date,Transaction Amount\n"
    "T1,C1,2025-01-02,100.50\n"
    "T2,C2,2025-01-03,220.00\n"
    "T3,C1,2025-02-04,75.25\n"
    "T4,C3,2025-02-05,310.00\n"
).encode("utf-8")

MAPPING = {
    "customer_id_field": "Customer ID",
    "date_field": "Transaction Date",
    "amount_field": "Transaction Amount",
    "transaction_id_field": "Transaction ID",
}


def _inspect(client, content=CSV, filename="transactions.csv"):
    return client.post(
        "/api/upload/inspect",
        files={"file": (filename, content, "text/csv")},
    )


def _upload_staged(client, staging_id, **overrides):
    data = {"staging_id": staging_id, **MAPPING}
    data.update(overrides)
    return client.post("/api/upload", data=data)


# ------------------------------------------------------------------ inspect

def test_inspect_returns_the_mapping_payload(client):
    response = _inspect(client)

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["staging_id"]
    assert body["n_rows"] == 4
    assert body["n_columns"] == 4
    assert body["suggested_mapping"]["customer_id_field"] == "Customer ID"
    assert body["date_format_detected"] == "ISO8601"
    assert len(body["column_profiles"]) == 4
    assert len(body["preview"]) == 4


def test_preview_is_an_alias_of_inspect(client):
    response = client.post(
        "/api/upload/preview",
        files={"file": ("t.csv", CSV, "text/csv")},
    )
    assert response.status_code == 200
    assert response.json()["n_rows"] == 4


def test_inspect_wraps_unsupported_files_as_a_400(client):
    response = _inspect(client, b"a,b\n1,2\n", "data.txt")

    assert response.status_code == 400
    assert response.json()["code"] == "invalid_file"
    assert "Unsupported file type" in response.json()["detail"]


def test_inspect_rejects_an_empty_file(client):
    response = _inspect(client, b"", "empty.csv")

    assert response.status_code == 400
    assert response.json()["code"] == "empty_file"


def test_inspect_rejects_files_over_the_size_limit(client, monkeypatch):
    monkeypatch.setattr(routes_upload, "MAX_UPLOAD_BYTES", 5)
    response = _inspect(client, b"a,b\n1,2\n", "big.csv")

    assert response.status_code == 413
    assert response.json()["code"] == "file_too_large"


# ------------------------------------------------------------------- upload

def test_upload_consumes_staging_and_creates_a_session(client):
    inspected = _inspect(client).json()
    staging_id = inspected["staging_id"]

    response = _upload_staged(client, staging_id)

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "success"
    assert body["session_id"]
    assert body["field_mapping"]["transaction_id_field"] == "Transaction ID"
    assert body["quality"]["kept_columns"] == [
        "Customer ID",
        "Transaction Date",
        "Transaction Amount",
        "Transaction ID",
    ]

    # staging is consumed exactly once
    assert staging_store.peek(staging_id, 1) is None

    sid = body["session_id"]
    assert session_store.get(sid, "upload_meta")["session_id"] == sid
    assert len(session_store.get(sid, "raw_records")) == 4
    assert session_store.get(sid, "field_mapping") == body["field_mapping"]


def test_upload_rejects_an_invalid_mapping_without_consuming_staging(client):
    staging_id = _inspect(client).json()["staging_id"]

    response = _upload_staged(client, staging_id, date_field="Nope")

    assert response.status_code == 400
    assert response.json()["code"] == "invalid_mapping"
    assert "Missing: date_field='Nope'" in response.json()["detail"]
    # The user can correct the mapping without re-uploading the file.
    assert staging_store.peek(staging_id, 1) is not None


TYPED_CSV = (
    "Transaction ID,Customer ID,Transaction Date,Transaction Amount,Transaction Type\n"
    "T1,C1,2025-01-02,100.50,Purchase\n"
    "T2,C2,2025-01-03,220.00,Refund\n"
    "T3,C1,2025-02-04,75.25,Purchase\n"
    "T4,C3,2025-02-05,310.00,Withdrawal\n"
).encode("utf-8")


def test_upload_stores_the_transaction_type_selection(client):
    staging_id = _inspect(client, TYPED_CSV, "typed.csv").json()["staging_id"]

    response = _upload_staged(
        client,
        staging_id,
        transaction_type_field="Transaction Type",
        transaction_type_values="Purchase, Refund",
    )

    assert response.status_code == 200, response.text
    field_mapping = response.json()["field_mapping"]
    assert field_mapping["transaction_type_field"] == "Transaction Type"
    assert field_mapping["transaction_type_values"] == ["Purchase", "Refund"]
    assert "Transaction Type" in response.json()["quality"]["kept_columns"]

    sid = response.json()["session_id"]
    records = session_store.get(sid, "raw_records")
    assert records[0]["Transaction Type"] == "Purchase"


def test_upload_rejects_a_type_column_that_is_the_amount_column(client):
    staging_id = _inspect(client, TYPED_CSV, "typed.csv").json()["staging_id"]

    response = _upload_staged(
        client, staging_id, transaction_type_field="Transaction Amount"
    )

    assert response.status_code == 400
    assert response.json()["code"] == "invalid_mapping"
    assert "transaction type column must be different" in response.json()["detail"]


def test_upload_rejects_unknown_staging_id(client):
    response = _upload_staged(client, "no-such-staging-id")

    assert response.status_code == 404
    assert response.json()["code"] == "staging_expired"


def test_upload_rejects_a_second_use_of_the_same_staging_id(client):
    staging_id = _inspect(client).json()["staging_id"]

    assert _upload_staged(client, staging_id).status_code == 200
    second = _upload_staged(client, staging_id)
    assert second.status_code == 404
    assert second.json()["code"] == "staging_expired"


def test_upload_rejects_another_companys_staging_id(client):
    staging_id = staging_store.put(
        company_id=2,
        df=pd.DataFrame(
            {
                "Customer ID": ["C1"],
                "Transaction Date": ["2025-01-01"],
                "Transaction Amount": [10.0],
            }
        ),
        filename="other.csv",
    )

    response = _upload_staged(
        client,
        staging_id,
        customer_id_field="Customer ID",
        date_field="Transaction Date",
        amount_field="Transaction Amount",
        transaction_id_field=None,
    )
    assert response.status_code == 404
    assert response.json()["code"] == "staging_expired"


def test_upload_legacy_file_path_still_works(client):
    response = client.post(
        "/api/upload",
        files={"file": ("t.csv", CSV, "text/csv")},
        data={
            "customer_id_field": "Customer ID",
            "date_field": "Transaction Date",
            "amount_field": "Transaction Amount",
            "transaction_id_field": "Transaction ID",
        },
    )
    assert response.status_code == 200, response.text
    assert response.json()["n_rows"] == 4


def test_upload_requires_a_file_or_staging_id(client):
    response = client.post("/api/upload", data=MAPPING)

    assert response.status_code == 400
    assert response.json()["code"] == "file_required"


def test_upload_requires_the_mapping_form_fields(client):
    response = client.post(
        "/api/upload", files={"file": ("t.csv", CSV, "text/csv")}
    )
    assert response.status_code == 422


# ------------------------------------------------------------- session guard

def test_session_info_reports_the_uploaded_stage(client):
    sid = _upload_staged(client, _inspect(client).json()["staging_id"]).json()[
        "session_id"
    ]

    response = client.get(f"/api/session/{sid}")

    assert response.status_code == 200
    body = response.json()
    assert body["session_id"] == sid
    assert body["valid"] is True
    assert body["stages"] == {
        "upload": True,
        "clustering": False,
        "fahp": False,
        "vikor": False,
        "sensitivity": False,
    }
    assert body["upload"]["session_id"] == sid
    assert body["expires_in_seconds"] > 0


def test_session_info_reflects_later_cached_stages(client, session_id):
    session_store.set(session_id, "raw_records", [{"a": 1}])
    session_store.set(session_id, "clustering_result", {"winning_k": 2})
    session_store.set(session_id, "stability_report:cluster_0", {"scenarios": []})

    body = client.get(f"/api/session/{session_id}").json()
    assert body["stages"]["upload"] is True
    assert body["stages"]["clustering"] is True
    assert body["stages"]["fahp"] is False
    assert body["stages"]["sensitivity"] is True


def test_session_info_unknown_session_is_404(client):
    response = client.get("/api/session/never-created")

    assert response.status_code == 404
    assert response.json()["code"] == "session_expired"


def test_session_info_hides_another_companys_session(client):
    sid = session_store.create_session(company_id=2)

    response = client.get(f"/api/session/{sid}")

    assert response.status_code == 404
    assert "not found or expired" in response.json()["detail"]
