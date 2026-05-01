import os
from typing import Optional
from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    OPENAI_API_KEY: Optional[str] = None
    OPENAI_MODEL: str = "gpt-4"
    OPENAI_BASE_URL: Optional[str] = None
    
    SANDBOX_TIMEOUT: int = 60
    SANDBOX_MAX_MEMORY_MB: int = 1024
    
    MAX_ITERATIONS: int = 100
    MAX_CANDIDATES_PER_ITERATION: int = 5
    
    LOG_LEVEL: str = "INFO"
    
    class Config:
        env_file = ".env"
        case_sensitive = True
    
    @property
    def has_openai_api_key(self) -> bool:
        return self.OPENAI_API_KEY is not None and self.OPENAI_API_KEY.strip() != ""


@lru_cache()
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
