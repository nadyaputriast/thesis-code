from fastapi import APIRouter, HTTPException, Depends

from app.schemas.auth_schema import (
    RegisterRequest,
    LoginRequest,
    TokenResponse,
    UserResponse,
)
from app.core.auth.security import create_access_token
from app.db import analysis_db, user_db
from app.dependencies.auth import get_current_user


router = APIRouter(
    prefix="/api/auth",
    tags=["Authentication"]
)

_PERSONAL_EMAIL_DOMAINS = {
    "aol.com",
    "fastmail.com",
    "gmail.com",
    "googlemail.com",
    "gmx.com",
    "hotmail.com",
    "icloud.com",
    "live.com",
    "mail.com",
    "me.com",
    "outlook.com",
    "proton.me",
    "protonmail.com",
    "yahoo.com",
    "yandex.com",
    "zoho.com",
}


def _email_domain(email: str) -> str:
    return email.rsplit("@", 1)[-1].strip().lower()


@router.post("/register", response_model=TokenResponse)
def register(payload: RegisterRequest):
    """
    Register a new user. Exactly one of two paths:

    - company_name: create a NEW company (409 if the name is taken). The
      response carries the company's join_code -- the only time it is
      returned by this endpoint; members can read it later via /me.
    - join_code: join the EXISTING company that owns that code.

    No email verification, no password reset. Minimal scope.
    """
    email = payload.email.strip().lower()

    # Check the email FIRST so a failed registration never leaves an
    # orphan company behind.
    if user_db.email_exists(email):
        raise HTTPException(status_code=400, detail="Email is already registered.")

    email_domain = _email_domain(email)
    created_company = False
    created_join_code = None

    if payload.join_code and payload.join_code.strip():
        company = analysis_db.get_company_by_join_code(payload.join_code)
        if company is None:
            raise HTTPException(status_code=400, detail="Invalid join code.")
        company_email_domain = company.get("email_domain")
        if not company_email_domain:
            raise HTTPException(
                status_code=409,
                detail=(
                    "This company's email domain is not configured. "
                    "Contact your company administrator."
                ),
            )
        if email_domain != company_email_domain.lower():
            raise HTTPException(
                status_code=403,
                detail=(
                    f"This company only accepts registrations from "
                    f"@{company_email_domain} email addresses. Your email domain "
                    f"(@{email_domain}) does not match. Please use an email address "
                    "from the same company domain."
                ),
            )
        company_id = company["company_id"]
        company_name = company["company_name"]
    else:
        if email_domain in _PERSONAL_EMAIL_DOMAINS:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Personal email providers (@{email_domain}) cannot be used to "
                    "create a company. Please register with your company email address."
                ),
            )
        try:
            company = analysis_db.create_company(payload.company_name, email_domain)
        except ValueError as e:
            raise HTTPException(status_code=409, detail=str(e))
        company_id = company["company_id"]
        company_name = company["company_name"]
        created_join_code = company["join_code"]
        created_company = True

    try:
        user_id = user_db.create_user(
            email=email,
            password=payload.password,
            company_id=company_id,
            display_name=payload.display_name,
        )
    except ValueError as e:
        if created_company:
            analysis_db.delete_company(company_id)  # roll back the new company
        raise HTTPException(status_code=400, detail=str(e))

    token = create_access_token(user_id, company_id, email)
    return TokenResponse(
        access_token=token,
        user_id=user_id,
        company_id=company_id,
        company_name=company_name,
        email=email,
        display_name=payload.display_name,
        join_code=created_join_code,
    )


@router.post("/login", response_model=TokenResponse)
def login(payload: LoginRequest):
    """
    Authenticate email + password. 401 on any failure (wrong password OR
    unknown email -- deliberately not distinguished).
    """
    user = user_db.authenticate(payload.email, payload.password)
    if user is None:
        raise HTTPException(
            status_code=401,
            detail="Invalid email or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    company_name = analysis_db.get_company_name(user["company_id"]) or ""
    token = create_access_token(user["user_id"], user["company_id"], user["email"])

    return TokenResponse(
        access_token=token,
        user_id=user["user_id"],
        company_id=user["company_id"],
        company_name=company_name,
        email=user["email"],
        display_name=user.get("display_name"),
    )


@router.get("/me", response_model=UserResponse)
def me(user=Depends(get_current_user)):
    """Current user's profile, including the company's join code."""
    return UserResponse(
        user_id=user["user_id"],
        email=user["email"],
        company_id=user["company_id"],
        company_name=user["company_name"],
        join_code=analysis_db.get_join_code(user["company_id"]),
    )
