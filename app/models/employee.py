from sqlalchemy import Column, Integer, String, Boolean, DateTime
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
from app.database import Base

class Employee(Base):
    __tablename__ = "employees"

    id            = Column(Integer, primary_key=True, index=True)
    name          = Column(String, nullable=False)
    employee_code = Column(String, unique=True, nullable=False)
    position      = Column(String, nullable=True)
    hashed_password = Column(String, nullable=False)
    role          = Column(String, default="employee")  # employee / admin
    is_active     = Column(Boolean, default=True)
    created_at    = Column(DateTime(timezone=True), server_default=func.now())

    attendances = relationship("Attendance", back_populates="employee")