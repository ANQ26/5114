import os
from typing import Optional, List
from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    OPENAI_API_KEY: Optional[str] = None
    OPENAI_MODEL: str = "gpt-4"
    OPENAI_BASE_URL: Optional[str] = None
    OPENAI_TEMPERATURE: float = 0.7
    OPENAI_MAX_TOKENS: int = 4000
    
    SANDBOX_TIMEOUT: int = 60
    SANDBOX_MAX_MEMORY_MB: int = 1024
    SANDBOX_ENABLE_SECURITY_CHECKS: bool = True
    SANDBOX_FORBIDDEN_MODULES: List[str] = [
        'os', 'sys', 'subprocess', 'shutil', 'multiprocessing', 'threading',
        'socket', 'http.client', 'urllib', 'requests', 'ftplib',
        'pickle', 'marshal', 'shelve', 'dbm', 'sqlite3',
        'ctypes', 'cffi', 'winreg',
    ]
    
    MAX_CONCURRENT_EXPERIMENTS: int = 2
    MAX_ITERATIONS: int = 100
    MAX_CANDIDATES_PER_ITERATION: int = 5
    MAX_QUEUE_SIZE: int = 100
    
    DEFAULT_SEARCH_ALGORITHM: str = "mcts"
    DEFAULT_PRIORITY: str = "normal"
    EXPLORATION_WEIGHT: float = 1.414
    
    LOG_LEVEL: str = "INFO"
    LOG_TO_FILE: bool = False
    LOG_FILE_PATH: str = "ai_scientist.log"
    
    SAVE_RESULTS_TO_DISK: bool = True
    RESULTS_DIRECTORY: str = "./results"
    
    ENABLE_CALLBACKS: bool = True
    
    class Config:
        env_file = ".env"
        case_sensitive = True
        env_prefix = "AI_SCIENTIST_"
    
    @property
    def has_openai_api_key(self) -> bool:
        return self.OPENAI_API_KEY is not None and self.OPENAI_API_KEY.strip() != ""
    
    def get_sandbox_config(self) -> dict:
        return {
            "timeout": self.SANDBOX_TIMEOUT,
            "max_memory_mb": self.SANDBOX_MAX_MEMORY_MB,
            "enable_security_checks": self.SANDBOX_ENABLE_SECURITY_CHECKS,
            "forbidden_modules": self.SANDBOX_FORBIDDEN_MODULES
        }
    
    def get_search_config(self) -> dict:
        return {
            "max_iterations": self.MAX_ITERATIONS,
            "max_candidates_per_iteration": self.MAX_CANDIDATES_PER_ITERATION,
            "exploration_weight": self.EXPLORATION_WEIGHT
        }
    
    def get_llm_config(self) -> dict:
        return {
            "model": self.OPENAI_MODEL,
            "temperature": self.OPENAI_TEMPERATURE,
            "max_tokens": self.OPENAI_MAX_TOKENS,
            "base_url": self.OPENAI_BASE_URL
        }


@lru_cache()
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
