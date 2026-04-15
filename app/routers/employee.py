from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from typing import List
from app.database import get_db
from app.models.employee import Employee
from app.schemas.employee import EmployeeCreate, EmployeeUpdate, EmployeeResponse
from app.middleware.auth import require_admin
import hashlib
import bcrypt
import json, os

def load_class_indices():
    path = os.path.join("ml", "class_indices.json")
    with open(path) as f:
        return json.load(f)

router = APIRouter(prefix="/employees", tags=["Employee"])
# pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

@router.get("/", response_model=List[EmployeeResponse])
def get_all(db: Session = Depends(get_db), _=Depends(require_admin)):
    return db.query(Employee).filter(Employee.is_active == True).all()

@router.post("/", response_model=EmployeeResponse)
@router.post("/", response_model=EmployeeResponse)
def create_employee(
    payload: EmployeeCreate,
    db: Session = Depends(get_db),
    _=Depends(require_admin)
):
    # Validasi employee_code harus ada di class_indices
    class_indices = load_class_indices()
    if payload.employee_code not in class_indices:
        raise HTTPException(
            status_code=400,
            detail=f"Employee code '{payload.employee_code}' tidak ditemukan di model. "
                   f"Pastikan format: 'Nama Lengkap_NIM'"
        )

    existing = db.query(Employee).filter(
        Employee.employee_code == payload.employee_code
    ).first()
    if existing:
        raise HTTPException(status_code=400, detail="Employee code sudah digunakan")

    sha = hashlib.sha256(payload.password.encode()).hexdigest().encode('utf-8')
    hashed = bcrypt.hashpw(sha, bcrypt.gensalt()).decode()

    emp = Employee(
        name=payload.name,
        employee_code=payload.employee_code,
        position=payload.position,
        hashed_password=hashed,
        role=payload.role,
    )
    db.add(emp)
    db.commit()
    db.refresh(emp)
    return emp


@router.patch("/{employee_id}", response_model=EmployeeResponse)
def update_employee(
    employee_id: int,
    payload: EmployeeUpdate,
    db: Session = Depends(get_db),
    _=Depends(require_admin)
):
    emp = db.query(Employee).filter(Employee.id == employee_id).first()
    if not emp:
        raise HTTPException(status_code=404, detail="Karyawan tidak ditemukan")

    data = payload.model_dump(exclude_unset=True)

    # Hash password kalau ada di payload
    if 'password' in data:
        sha = hashlib.sha256(data.pop('password').encode()).hexdigest().encode('utf-8')
        emp.hashed_password = bcrypt.hashpw(sha, bcrypt.gensalt()).decode()

    for field, value in data.items():
        setattr(emp, field, value)

    db.commit()
    db.refresh(emp)
    return emp

@router.delete("/{employee_id}")
def delete_employee(
    employee_id: int,
    db: Session = Depends(get_db),
    _=Depends(require_admin)
):
    emp = db.query(Employee).filter(Employee.id == employee_id).first()
    if not emp:
        raise HTTPException(status_code=404, detail="Karyawan tidak ditemukan")

    emp.is_active = False  # soft delete
    db.commit()
    return {"message": "Karyawan berhasil dinonaktifkan"}