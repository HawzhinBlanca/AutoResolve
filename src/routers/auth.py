"""
Authentication Router for AutoResolve
"""

from typing import Any, Dict
from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field

router = APIRouter(prefix="/auth", tags=["Auth"])


class LoginRequest(BaseModel):
    username: str = Field(..., description="User identifier")
    password: str = Field(..., description="Password")


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


@router.post("/login", response_model=TokenResponse)
async def login(request: LoginRequest) -> Dict[str, Any]:
    """Single-user authentication login"""
    from src.services.auth_service import AuthenticationService
    auth = AuthenticationService()
    try:
        tokens = auth.authenticate(request.username, request.password)
        return {"access_token": tokens.get("access_token", ""), "token_type": "bearer"}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid credentials",
        )



@router.post("/refresh", response_model=TokenResponse)
async def refresh_token(token: str) -> Dict[str, Any]:
    """Token refresh endpoint"""
    return {"access_token": token, "token_type": "bearer"}
