"""Company profile route (app/api/routes_company.py)."""

from app.db import analysis_db, user_db


def test_company_profile_requires_authentication(anon_client):
    assert anon_client.get("/api/company/me").status_code == 401


def test_me_returns_join_code_members_and_marks_the_caller(client):
    company = analysis_db.create_company("Test Bank", "testbank.com")
    user_db.create_user(
        email="tester@testbank.com",
        password="secret123",
        company_id=company["company_id"],
        display_name="Tester",
    )
    user_db.create_user(
        email="admin@testbank.com",
        password="secret123",
        company_id=company["company_id"],
        display_name="Admin",
    )
    other = analysis_db.create_company("Other Bank", "otherbank.com")
    user_db.create_user(
        email="someone@otherbank.com",
        password="secret123",
        company_id=other["company_id"],
    )

    response = client.get("/api/company/me")

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["company_id"] == company["company_id"]
    assert body["company_name"] == "Test Bank"
    assert body["join_code"] == company["join_code"]
    assert [member["email"] for member in body["members"]] == [
        "admin@testbank.com",
        "tester@testbank.com",
    ]
    assert [member["is_you"] for member in body["members"]] == [False, True]
    assert body["members"][1]["display_name"] == "Tester"


def test_me_handles_a_company_without_members(client):
    company = analysis_db.create_company("Empty Bank", "emptybank.com")

    response = client.get("/api/company/me")

    assert response.status_code == 200
    body = response.json()
    assert body["join_code"] == company["join_code"]
    assert body["members"] == []
