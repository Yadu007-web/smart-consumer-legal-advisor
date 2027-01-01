from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from backend.app.database import get_db
from backend.app.schemas.user import UserCreate, UserResponse
from backend.app.services.user_service import register_user


from backend.app.models.user import User
from backend.app.core.security import verify_password
from backend.app.core.jwt import create_access_token
from backend.app.schemas.user import UserLogin, TokenResponse

from backend.app.core.dependencies import get_current_user

from backend.app.core.dependencies import require_roles

router = APIRouter(prefix="/users", tags=["Users"])


@router.post("/register", response_model=UserResponse, status_code=201)
def create_user(user: UserCreate, db: Session = Depends(get_db)):

    try:
        return register_user(db, user)

    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error))

@router.post("/login", response_model=TokenResponse)
def login_user(
    credentials: UserLogin,
    db: Session = Depends(get_db)
):
    user = db.query(User).filter(
        User.email == str(credentials.email)
    ).first()

    if not user or not verify_password(
        credentials.password,
        user.password_hash
    ):
        raise HTTPException(
            status_code=401,
            detail="Invalid email or password"
        )

    if not user.is_active:
        raise HTTPException(
            status_code=403,
            detail="Account is inactive"
        )

    access_token = create_access_token(
        {"sub": str(user.id), "role": user.role}
    )

    return {
        "access_token": access_token,
        "token_type": "bearer"
    }

@router.get("/me", response_model=UserResponse)
def get_my_profile(
    current_user: User = Depends(get_current_user)
):
    return current_user

@router.get("/admin-check")
def admin_check(
    current_user: User = Depends(require_roles("admin"))
):
    return {
        "message": "Admin access granted",
        "user": current_user.full_name,
        "role": current_user.role
    }