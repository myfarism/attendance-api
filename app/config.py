from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    DATABASE_URL: str
    SECRET_KEY: str
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 480
    TFLITE_MODEL_PATH: str
    CLASS_INDICES_PATH: str
    CONFIDENCE_THRESHOLD: float = 0.85
    DATASET_DIR: str = "ml/dataset"
    KERAS_MODEL_PATH: str = "ml/mobilenet_face_attendance.keras"
    TFLITE_MODEL_PATH: str = "ml/mobilenet_face_attendance.tflite"
    CLASS_INDICES_PATH: str = "ml/class_indices.json"

    class Config:
        env_file = ".env"

settings = Settings()