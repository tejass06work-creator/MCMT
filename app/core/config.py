from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    PROJECT_NAME: str = "MCMT Tracking API"
    DATABASE_URL: str
    QDRANT_HOST: str
    QDRANT_PORT: int = 6333
    REDIS_URL: str

settings = Settings()