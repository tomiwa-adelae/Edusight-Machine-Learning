from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    NESTJS_URL: str = "http://localhost:8000"
    ML_PORT: int = 8001

    class Config:
        env_file = ".env"


settings = Settings()
