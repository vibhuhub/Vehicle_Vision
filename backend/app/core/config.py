from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


# backend/
BASE_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    app_name: str = "Vehicle Vision Backend"
    app_version: str = "1.0.0"
    app_description: str = (
        "Professional vehicle detection, number-plate recognition, "
        "tracking and authorization backend."
    )

    debug: bool = True

    api_prefix: str = "/api"

    host: str = "127.0.0.1"
    port: int = 8000

    frontend_url: str = "http://localhost:5173"

    vehicle_model_path: str = "ai_models/yolo11n.pt"
    plate_model_path: str = "ai_models/license_plate_detector.pt"

    database_path: str = "database/vehicle_vision.db"
    input_directory: str = "inputs"
    output_directory: str = "outputs"

    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    @property
    def absolute_vehicle_model_path(self) -> Path:
        return BASE_DIR / self.vehicle_model_path

    @property
    def absolute_plate_model_path(self) -> Path:
        return BASE_DIR / self.plate_model_path

    @property
    def absolute_database_path(self) -> Path:
        return BASE_DIR / self.database_path

    @property
    def absolute_input_directory(self) -> Path:
        return BASE_DIR / self.input_directory

    @property
    def absolute_output_directory(self) -> Path:
        return BASE_DIR / self.output_directory


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()