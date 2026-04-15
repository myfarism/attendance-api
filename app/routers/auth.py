from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy.orm import Session
from jose import jwt
from datetime import datetime, timedelta, timezone
from app.database import get_db
from app.models.employee import Employee
from app.schemas.auth import TokenResponse
from app.config import settings
import hashlib
import bcrypt

router = APIRouter(prefix="/auth", tags=["Auth"])
# pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

def create_token(employee_code: str, role: str) -> str:
    expire = datetime.now(timezone.utc) + timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES)
    return jwt.encode(
        {"sub": employee_code, "role": role, "exp": expire},
        settings.SECRET_KEY,
        algorithm=settings.ALGORITHM
    )

@router.post("/login", response_model=TokenResponse)
def login(
    form: OAuth2PasswordRequestForm = Depends(),
    db: Session = Depends(get_db)
):
    import hashlib, bcrypt as bcrypt_lib

    employee = db.query(Employee).filter(
        Employee.employee_code == form.username,
        Employee.is_active == True
    ).first()

    if not employee:
        print(f"DEBUG: employee '{form.username}' tidak ditemukan")
        raise HTTPException(status_code=401, detail="Employee code atau password salah")

    # Debug verify
    sha = hashlib.sha256(form.password.encode()).hexdigest().encode('utf-8')
    stored = employee.hashed_password.encode('utf-8')
    match = bcrypt_lib.checkpw(sha, stored)
    print(f"DEBUG: password match = {match}")
    print(f"DEBUG: stored hash = {employee.hashed_password}")

    if not match:
        raise HTTPException(status_code=401, detail="Employee code atau password salah")

    token = create_token(employee.employee_code, employee.role)
    return TokenResponse(access_token=token, role=employee.role, name=employee.name)