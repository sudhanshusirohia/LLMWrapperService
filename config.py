from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    claude_cli: str = Field(default="claude", alias="CLAUDE_CLI")
    codex_cli: str = Field(default="codex", alias="CODEX_CLI")
    ollama_base_url: str = Field(default="http://localhost:11434", alias="OLLAMA_BASE_URL")
    default_backend: str = Field(default="claude", alias="DEFAULT_BACKEND")
    host: str = Field(default="127.0.0.1", alias="HOST")
    port: int = Field(default=8000, alias="PORT")
    google_api_key: str = Field(default="", alias="GOOGLE_API_KEY")
    gemini_model: str = Field(default="gemini-3.5-flash", alias="GEMINI_MODEL")

    model_config = {"env_file": ".env", "populate_by_name": True, "extra": "ignore"}


settings = Settings()
