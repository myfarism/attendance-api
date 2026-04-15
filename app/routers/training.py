# app/routers/training.py
import os
import shutil
from fastapi import APIRouter, File, UploadFile, Depends, HTTPException, Form
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session
from typing import List
import hashlib
import bcrypt

from app.database import get_db
from app.models.employee import Employee
from app.middleware.auth import require_admin
from app.config import settings
from app.services.trainer import start_training_job, get_job_status
from app.services.inference import inference_service

router = APIRouter(prefix="/training", tags=["Training"])


@router.post("/register-with-photos")
async def register_with_photos(
    name: str = Form(...),
    employee_code: str = Form(...),
    password: str = Form(...),
    role: str = Form(default="employee"),
    position: str = Form(default=""),
    photos: List[UploadFile] = File(...),
    db: Session = Depends(get_db),
    _=Depends(require_admin),
):
    """
    Daftarkan karyawan baru beserta foto wajah,
    lalu trigger incremental training.
    """
    if len(photos) < 5:
        raise HTTPException(
            status_code=400,
            detail=f"Minimal 5 foto diperlukan, diterima {len(photos)}"
        )

    # Validasi employee_code belum ada di DB
    existing = db.query(Employee).filter(
        Employee.employee_code == employee_code
    ).first()
    if existing:
        raise HTTPException(status_code=400, detail="Employee code sudah digunakan")

    # Simpan foto ke folder dataset
    employee_dir = os.path.join(settings.DATASET_DIR, employee_code)
    os.makedirs(employee_dir, exist_ok=True)

    saved = 0
    for i, photo in enumerate(photos):
        if not photo.content_type.startswith("image/"):
            continue
        contents = await photo.read()
        ext = photo.filename.split('.')[-1] if '.' in photo.filename else 'jpg'
        out_path = os.path.join(employee_dir, f"photo_{i:04d}.{ext}")
        with open(out_path, 'wb') as f:
            f.write(contents)
        saved += 1

    if saved < 5:
        shutil.rmtree(employee_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail="Gagal menyimpan foto")

    # Simpan karyawan ke DB
    sha = hashlib.sha256(password.encode()).hexdigest().encode('utf-8')
    hashed = bcrypt.hashpw(sha, bcrypt.gensalt()).decode()

    emp = Employee(
        name=name,
        employee_code=employee_code,
        position=position,
        hashed_password=hashed,
        role=role,
        is_active=True,
    )
    db.add(emp)
    db.commit()
    db.refresh(emp)

    # Trigger incremental training di background
    job_id = start_training_job(
        dataset_dir=settings.DATASET_DIR,
        model_keras_path=settings.KERAS_MODEL_PATH,
        model_tflite_path=settings.TFLITE_MODEL_PATH,
        class_indices_path=settings.CLASS_INDICES_PATH,
    )

    return {
        "message": f"Karyawan '{name}' berhasil didaftarkan dengan {saved} foto.",
        "employee_id": emp.id,
        "job_id": job_id,
        "photos_saved": saved,
    }


@router.get("/status/{job_id}")
def training_status(
    job_id: str,
    _=Depends(require_admin),
):
    """Cek status training job."""
    status = get_job_status(job_id)
    if status["status"] == "not_found":
        raise HTTPException(status_code=404, detail="Job tidak ditemukan")
    return status


@router.post("/reload-model")
def reload_model(_=Depends(require_admin)):
    """
    Reload inference service dengan model terbaru setelah training selesai.
    """
    try:
        inference_service.reload()
        return {"message": "Model berhasil direload", "classes": len(inference_service.idx_to_class)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Gagal reload model: {str(e)}")