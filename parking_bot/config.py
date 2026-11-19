"""Central configuration, loaded from environment / .env."""
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    anthropic_api_key: str = ""
    llm_model: str = "claude-sonnet-5-5"
    # Local ONNX model (fastembed): no API key, no rate limit.
    embedding_model: str = "BAAI/bge-small-en-v1.5"

    storage_dir: Path = ROOT / "storage"
    static_docs_dir: Path = ROOT / "parking_bot" / "data" / "static"
    collection_name: str = "parking_static"
    retrieval_k: int = 3

    # Administrator notification (email over SMTP). Without smtp_host requests go to a local outbox file.
    smtp_host: str = ""
    smtp_port: int = 1025
    smtp_user: str = ""
    smtp_password: str = ""
    smtp_starttls: bool = False
    admin_email: str = "admin@safepark.example"
    sender_email: str = "bot@safepark.example"

    @property
    def admin_outbox_path(self) -> Path:
        return self.storage_dir / "admin_outbox.jsonl"

    @property
    def qdrant_path(self) -> Path:
        return self.storage_dir / "qdrant"

    @property
    def sqlite_path(self) -> Path:
        return self.storage_dir / "parking.db"


@lru_cache
def get_settings() -> Settings:
    return Settings()
