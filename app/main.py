from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.routers import predict, employee, attendance, auth, training
from app.database import Base, engine
from app.seed import run_seed

Base.metadata.create_all(bind=engine)

app = FastAPI(
    title="Attendance API — Raja Buku Tahunan",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth.router)
app.include_router(predict.router)
app.include_router(employee.router)
app.include_router(attendance.router)
app.include_router(training.router)

@app.on_event("startup")
def on_startup():
    run_seed()

@app.get("/health")
def health():
    return {"status": "ok"}