from pydantic import BaseModel, Field, model_validator
from typing import Optional


class RegisterRequest(BaseModel):
    email: str = Field(..., min_length=3, description="User email (unique).")
    password: str = Field(..., min_length=6, description="Plaintext password, min 6 chars.")
    company_name: Optional[str] = Field(
        None, description="Create a NEW company with this name (must not already exist)."
    )
    join_code: Optional[str] = Field(
        None, description="Join an EXISTING company using its join code."
    )
    display_name: Optional[str] = Field(None, description="Optional display name.")

    @model_validator(mode="after")
    def exactly_one_path(self):
        has_name = bool(self.company_name and self.company_name.strip())
        has_code = bool(self.join_code and self.join_code.strip())
        if has_name == has_code:
            raise ValueError(
                "Provide exactly one of: company_name (create a new company) "
                "or join_code (join an existing company)."
            )
        return self


class LoginRequest(BaseModel):
    email: str
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user_id: int
    company_id: int
    company_name: str
    email: str
    display_name: Optional[str] = None
    join_code: Optional[str] = Field(
        None, description="Only set when this registration CREATED the company."
    )


class UserResponse(BaseModel):
    user_id: int
    email: str
    company_id: int
    company_name: str
    join_code: Optional[str] = None
