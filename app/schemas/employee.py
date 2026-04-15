from pydantic import BaseModel
from typing import Optional
from datetime import datetime

class EmployeeCreate(BaseModel):
    name: str
    employee_code: str
    position: Optional[str] = None
    password: str
    role: str = "employee"

class EmployeeUpdate(BaseModel):
    name: Optional[str] = None
    employee_code: Optional[str] = None
    position: Optional[str] = None
    role: Optional[str] = None
    password: Optional[str] = None

class EmployeeResponse(BaseModel):
    id: int
    name: str
    employee_code: str
    position: Optional[str]
    is_active: bool
    role: str
    created_at: datetime

    class Config:
        from_attributes = True