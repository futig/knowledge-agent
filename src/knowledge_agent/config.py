from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    vault_path: Path = Path("vault")
    state_dir: Path = Path("state")
    telegram_bot_token: SecretStr = SecretStr("")
    allowed_user_id: int = Field(default=0, ge=0)
    llm_api_key: SecretStr = SecretStr("")
    llm_model: str = "gpt-4.1-mini"
    llm_base_url: str = "https://api.openai.com/v1"
    langfuse_enabled: bool = False
    langfuse_public_key: SecretStr = SecretStr("")
    langfuse_secret_key: SecretStr = SecretStr("")
    langfuse_base_url: str = "https://cloud.langfuse.com"
    langfuse_capture_content: bool = False
    max_tool_rounds: int = Field(default=10, ge=2, le=50)
    proposal_ttl_hours: int = Field(default=24, ge=1, le=168)
    max_note_bytes: int = Field(default=262144, ge=1024, le=1048576)
    max_input_bytes: int = Field(default=49152, ge=1024, le=131072)
    request_timeout_seconds: int = Field(default=300, ge=5, le=3600)
    max_request_tokens: int = Field(default=120000, ge=1000, le=10000000)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    retention_days: int = Field(default=30, ge=1, le=3650)
    retention_cleanup_interval_seconds: float = Field(default=86400.0, ge=0, le=2592000)

    @model_validator(mode="after")
    def validate_paths(self):
        self.vault_path = self.vault_path.expanduser().resolve()
        self.state_dir = self.state_dir.expanduser().resolve()
        if not self.vault_path.is_dir():
            raise ValueError("VAULT_PATH must be an existing directory")
        if self.state_dir.is_relative_to(self.vault_path):
            raise ValueError("STATE_DIR must be outside VAULT_PATH")
        parsed = urlparse(self.llm_base_url)
        if parsed.scheme != "https" and not (
            parsed.scheme == "http" and parsed.hostname in {"localhost", "127.0.0.1", "::1"}
        ):
            raise ValueError("LLM_BASE_URL requires HTTPS, except for localhost")
        parsed_lf = urlparse(self.langfuse_base_url)
        if self.langfuse_enabled:
            if not (
                self.langfuse_public_key.get_secret_value()
                and self.langfuse_secret_key.get_secret_value()
            ):
                raise ValueError("LANGFUSE_ENABLED requires public and secret keys")
            if parsed_lf.scheme != "https" and not (
                parsed_lf.scheme == "http"
                and parsed_lf.hostname in {"localhost", "127.0.0.1", "::1"}
            ):
                raise ValueError("LANGFUSE_BASE_URL requires HTTPS except for localhost")
        return self

    def require_credentials(self, *, telegram: bool = False):
        if not self.llm_api_key.get_secret_value():
            raise ValueError("Set LLM_API_KEY in .env")
        if telegram and (
            not self.telegram_bot_token.get_secret_value() or self.allowed_user_id == 0
        ):
            raise ValueError("Set TELEGRAM_BOT_TOKEN and ALLOWED_USER_ID in .env")
