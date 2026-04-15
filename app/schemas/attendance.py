from pydantic import BaseModel
from typing import Optional
from datetime import date, datetime

class AttendanceResponse(BaseModel):
    id: int
    employee_id: int
    employee_name: str
    date: date
    check_in: Optional[datetime]
    check_out: Optional[datetime]
    confidence: float
    status: str

    class Config:
        from_attributes = True

class AttendanceSummary(BaseModel):
    total_present: int
    total_late: int
    total_absent: int