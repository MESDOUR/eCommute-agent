"""
Centralized Configuration
Uses pydantic-settings for validated environment variables
"""

from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    """
    Application configuration settings.
    Environment variables will override defaults.
    """

    # LLM Configuration

    anthropic_api_key: str = ""
    deepseek_api_key: str = ""
    primary_model: str = ""
    fallback_model: str = ""

    # LangSmith
    #    langchain_tracing_v2: bool = True
    #    langchain_api_key: str = ""
    #   langchain_project: str = "ecommute-agent-api"

    # Application
    app_env: str = "development"
    log_level: str = "INFO"
    rate_limit: str = "20/minute"
    cache_ttl_seconds: int = 300
    max_retries: int = 3

    model_config = {"env_file": ".env", "extra": "ignore"}

    @property
    def is_production(self) -> bool:
        return self.app_env == "production"

    @property
    def get_primary_model(self) -> str:
        return self.primary_model

    @property
    def get_fallback_model(self) -> str:
        return self.fallback_model


@lru_cache
def get_settings() -> Settings:
    """Cached settings instance - loaded once, reused everywhere."""
    return Settings()
