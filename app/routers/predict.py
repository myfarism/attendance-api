from fastapi import APIRouter, UploadFile, File, Depends, HTTPException
from sqlalchemy.orm import Session
from datetime import date, datetime, timezone
from app.database import get_db
from app.services.inference import inference_service
from app.models.employee import Employee
from app.models.attendance import Attendance
from app.middleware.auth import get_current_user

router = APIRouter(prefix="/predict", tags=["Predict"])

@router.post("/checkin")
async def checkin(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    current_user = Depends(get_current_user)
):
    try:
        image_bytes = await file.read()
        result = inference_service.predict(image_bytes)

        if not result["recognized"]:
            raise HTTPException(status_code=422, detail=result["message"])

        # Cari employee berdasarkan employee_code dari hasil prediksi
        employee = db.query(Employee).filter(
            Employee.employee_code == result["employee_code"],
            Employee.is_active == True
        ).first()

        if not employee:
            raise HTTPException(status_code=404, detail="Karyawan tidak ditemukan di database")

        today = date.today()

        # Cek apakah sudah check-in hari ini
        existing = db.query(Attendance).filter(
            Attendance.employee_id == employee.id,
            Attendance.date == today
        ).first()

        if existing and existing.check_in:
            return {
                "status": "already_checked_in",
                "employee_name": employee.name,
                "check_in": existing.check_in.isoformat(),
                "confidence": result["confidence"],
                "message": "Kamu sudah melakukan check-in hari ini"  # ← tambah ini
            }

        # Simpan check-in baru
        now = datetime.now(timezone.utc)
        if existing:
            existing.check_in = now
            existing.confidence = result["confidence"]
        else:
            attendance = Attendance(
                employee_id=employee.id,
                date=today,
                check_in=now,
                confidence=result["confidence"],
                status="present"
            )
            db.add(attendance)

        db.commit()

        return {
            "status": "success",
            "employee_name": employee.name,
            "check_in": now.isoformat(),
            "confidence": result["confidence"],
            "message": "Check-in berhasil"
        }
    except HTTPException:
        raise
    except Exception as e:
        print(f"DEBUG: UNEXPECTED ERROR = {type(e).__name__}: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal error: {str(e)}")