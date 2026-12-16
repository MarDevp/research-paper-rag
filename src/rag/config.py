"""Central configuration, loaded from environment variables and the .env file."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings. Field names map to env vars (case-insensitive)."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Gemini
    gemini_api_key: str = ""
    generation_model: str = "gemini-3.5-flash-lite"
    judge_model: str = "gemini-3.5-flash-lite"
    embedding_model: str = "gemini-embedding-001"
    embedding_dim: int = 768

    # Chunking and retrieval
    chunk_size: int = 1000
    chunk_overlap: int = 150
    top_k: int = 5

    # Storage
    chroma_dir: str = "data/chroma"
    collection_name: str = "papers"

    # Loader
    strip_references: bool = True

    def require_api_key(self) -> str:
        """Return the API key or fail with a clear message."""
        if not self.gemini_api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Copy .env.example to .env and add your key."
            )
        return self.gemini_api_key


@lru_cache
def get_settings() -> Settings:
    """Return the cached settings instance."""
    return Settings()
