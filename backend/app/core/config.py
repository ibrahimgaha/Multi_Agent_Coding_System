from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=Path(__file__).resolve().parents[3] / ".env", extra="ignore"
    )

    app_name: str = "Multi-Agent Coding System"
    environment: str = "development"
    log_level: str = "INFO"
    database_url: str = "postgresql+psycopg://localhost:5432/coding"
    redis_url: str = "redis://localhost:6379/0"
    health_timeout_seconds: float = Field(default=3.0, gt=0, le=30)
    cors_origins: list[str] = ["http://localhost:5173"]
    llm_provider: Literal["none", "openai", "xai", "groq", "ollama"] = "none"
    llm_model: str = ""
    openai_api_key: SecretStr | None = None
    xai_api_key: SecretStr | None = None
    groq_api_key: SecretStr | None = None
    ollama_base_url: str = "http://localhost:11434"
    llm_timeout_seconds: float = Field(default=60, gt=0, le=300)
    groq_token_budget: int = Field(default=8000, ge=1000, le=1_000_000)
    groq_budget_utilization: float = Field(default=0.85, gt=0, le=0.95)
    groq_output_tokens: int = Field(default=1536, ge=128, le=32768)
    groq_edit_output_tokens: int = Field(default=2048, ge=256, le=32768)
    develop_max_files: int = Field(default=6, ge=1, le=12)
    develop_candidate_files: int = Field(default=18, ge=1, le=64)
    groq_context_retries: int = Field(default=4, ge=0, le=8)
    groq_rate_retries: int = Field(default=2, ge=0, le=5)
    llm_transient_retries: int = Field(default=2, ge=0, le=5)
    groq_max_backoff_seconds: float = Field(default=65, gt=0, le=120)
    groq_redis_lock: bool = False
    development_agent_url: str = "http://127.0.0.1:9999"
    agent_public_url: str = "http://127.0.0.1:9999/"
    agent_timeout_seconds: float = Field(default=90, gt=0, le=300)
    execution_agent_timeout_seconds: float = Field(default=1800, gt=0, le=3600)
    max_clarifications: int = Field(default=3, ge=1, le=10)
    execution_enabled: bool = False
    repository_root: Path | None = None
    workspace_root: Path = Path(".workspaces")
    testing_agent_url: str = "http://127.0.0.1:9998"
    review_agent_url: str = "http://127.0.0.1:9997"
    sandbox_url: str = "http://127.0.0.1:9996"
    sandbox_token: SecretStr | None = None
    github_repository_url: str = "https://github.com/ibrahimgaha/agent-generated-projects.git"
    github_token: SecretStr | None = None
    sandbox_timeout_seconds: int = Field(default=120, ge=5, le=600)
    max_repairs: int = Field(default=3, ge=0, le=3)


@lru_cache
def get_settings() -> Settings:
    return Settings()
