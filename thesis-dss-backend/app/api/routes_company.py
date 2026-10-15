# app/api/routes_company.py
from fastapi import APIRouter, Depends, HTTPException

from app.db import analysis_db, user_db
from app.dependencies.auth import get_current_user


router = APIRouter(prefix="/api/company", tags=["Company"])


@router.get("/me")
def get_my_company(user=Depends(get_current_user)):
    """
    Return the caller's company profile: name, join_code, member list.
    Used by the Company Settings page.
    """
    join_code = analysis_db.get_join_code(user["company_id"])
    members = user_db.list_users_by_company(user["company_id"])

    return {
        "company_id": user["company_id"],
        "company_name": user["company_name"],
        "join_code": join_code,
        "members": [
            {
                "user_id": m["user_id"],
                "email": m["email"],
                "display_name": m.get("display_name"),
                "created_at": m["created_at"],
                "is_you": m["user_id"] == user["user_id"],
            }
            for m in members
        ],
    }