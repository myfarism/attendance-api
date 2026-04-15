# app/seed.py
import hashlib
import bcrypt
from sqlalchemy.orm import Session
from app.database import SessionLocal
from app.models.employee import Employee


def seed_admin(db: Session):
    existing = db.query(Employee).filter(
        Employee.employee_code == "admin"
    ).first()

    if existing:
        print("SEED: Admin sudah ada, skip.")
        return

    sha = hashlib.sha256("admin123".encode()).hexdigest().encode('utf-8')
    hashed = bcrypt.hashpw(sha, bcrypt.gensalt()).decode()

    admin = Employee(
        name="Administrator",
        employee_code="admin",
        position="Admin",
        hashed_password=hashed,
        role="admin",
        is_active=True,
    )
    db.add(admin)
    db.commit()
    print("SEED: Admin berhasil dibuat.")
    print("SEED: employee_code = admin")
    print("SEED: password      = admin123")


def run_seed():
    db = SessionLocal()
    try:
        seed_admin(db)
    finally:
        db.close()


if __name__ == "__main__":
    run_seed()