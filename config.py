from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    claude_cli: str = Field(default="claude", alias="CLAUDE_CLI")
    codex_cli: str = Field(default="codex", alias="CODEX_CLI")
    ollama_base_url: str = Field(default="http://localhost:11434", alias="OLLAMA_BASE_URL")
    default_backend: str = Field(default="claude", alias="DEFAULT_BACKEND")
    host: str = Field(default="127.0.0.1", alias="HOST")
    port: int = Field(default=8000, alias="PORT")

    model_config = {"env_file": ".env", "populate_by_name": True}


settings = Settings()
