from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session, joinedload
from typing import List, Optional
from datetime import date, datetime, timezone
from app.database import get_db
from app.models.attendance import Attendance
from app.models.employee import Employee
from app.schemas.attendance import AttendanceResponse
from app.middleware.auth import get_current_user, require_admin
from datetime import date


router = APIRouter(prefix="/attendance", tags=["Attendance"])

@router.get("/today", response_model=List[dict])
def get_today(db: Session = Depends(get_db), _=Depends(require_admin)):
    today = date.today()
    records = (
        db.query(Attendance)
        .options(joinedload(Attendance.employee))
        .filter(Attendance.date == today)
        .all()
    )
    return [
        {
            "id": r.id,
            "employee_name": r.employee.name,
            "employee_code": r.employee.employee_code,
            "check_in": r.check_in.isoformat() if r.check_in else None,
            "check_out": r.check_out.isoformat() if r.check_out else None,
            "status": r.status,
            "confidence": r.confidence,
        }
        for r in records
    ]

@router.get("/history", response_model=List[dict])
def get_history(
    start_date: Optional[date] = Query(default=None),
    end_date: Optional[date] = Query(default=None),
    employee_code: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
    _=Depends(require_admin)
):
    q = db.query(Attendance).options(joinedload(Attendance.employee))

    if start_date:
        q = q.filter(Attendance.date >= start_date)
    if end_date:
        q = q.filter(Attendance.date <= end_date)
    if employee_code:
        q = q.join(Employee).filter(Employee.employee_code == employee_code)

    records = q.order_by(Attendance.date.desc()).all()
    return [
        {
            "id": r.id,
            "employee_name": r.employee.name,
            "employee_code": r.employee.employee_code,
            "date": r.date.isoformat(),
            "check_in": r.check_in.isoformat() if r.check_in else None,
            "check_out": r.check_out.isoformat() if r.check_out else None,
            "status": r.status,
            "confidence": r.confidence,
        }
        for r in records
    ]

@router.post("/checkout")
def checkout(
    db: Session = Depends(get_db),
    current_user = Depends(get_current_user)
):
    today = date.today()
    emp = db.query(Employee).filter(
        Employee.employee_code == current_user["employee_code"]
    ).first()

    record = db.query(Attendance).filter(
        Attendance.employee_id == emp.id,
        Attendance.date == today
    ).first()

    if not record or not record.check_in:
        return {"status": "error", "message": "Belum melakukan check-in hari ini"}

    if record.check_out:
        return {"status": "already_checked_out", "check_out": record.check_out.isoformat()}

    record.check_out = datetime.now(timezone.utc)
    db.commit()
    return {"status": "success", "check_out": record.check_out.isoformat()}

@router.get("/me", response_model=List[dict])
def my_attendance(
    db: Session = Depends(get_db),
    current_user = Depends(get_current_user)
):
    emp = db.query(Employee).filter(
        Employee.employee_code == current_user["employee_code"]
    ).first()

    records = (
        db.query(Attendance)
        .filter(Attendance.employee_id == emp.id)
        .order_by(Attendance.date.desc())
        .limit(30)
        .all()
    )
    return [
        {
            "date": r.date.isoformat(),
            "check_in": r.check_in.isoformat() if r.check_in else None,
            "check_out": r.check_out.isoformat() if r.check_out else None,
            "status": r.status,
        }
        for r in records
    ]

@router.get("/me/today")
def get_my_today(
    db: Session = Depends(get_db),
    current_user=Depends(get_current_user)
):
    employee = db.query(Employee).filter(
        Employee.employee_code == current_user["employee_code"]
    ).first()

    if not employee:
        raise HTTPException(status_code=404, detail="Karyawan tidak ditemukan")

    today = date.today()
    record = db.query(Attendance).filter(
        Attendance.employee_id == employee.id,
        Attendance.date == today
    ).first()

    if not record:
        raise HTTPException(status_code=404, detail="Record tidak ditemukan")

    return {
        "check_in": record.check_in.isoformat() if record.check_in else None,
        "check_out": record.check_out.isoformat() if record.check_out else None,
        "status": record.status,
    }
