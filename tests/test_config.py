import pytest

from rag.config import Settings

SETTING_VARS = [
    "GEMINI_API_KEY",
    "GENERATION_MODEL",
    "JUDGE_MODEL",
    "EMBEDDING_MODEL",
    "EMBEDDING_DIM",
    "CHUNK_SIZE",
    "CHUNK_OVERLAP",
    "TOP_K",
    "CHROMA_DIR",
    "COLLECTION_NAME",
    "STRIP_REFERENCES",
]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    """Remove every setting variable so each test starts from a known state."""
    for name in SETTING_VARS:
        monkeypatch.delenv(name, raising=False)


def test_defaults_when_only_api_key_is_set(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    settings = Settings(_env_file=None)  # ignore the real .env file

    assert settings.gemini_api_key == "test-key"
    assert settings.generation_model == "gemini-3.5-flash-lite"
    assert settings.judge_model == "gemini-3.5-flash-lite"
    assert settings.embedding_model == "gemini-embedding-001"
    assert settings.embedding_dim == 768
    assert settings.chunk_size == 1000
    assert settings.chunk_overlap == 150
    assert settings.top_k == 5
    assert settings.collection_name == "papers"
    assert settings.strip_references is True


def test_env_var_overrides_default(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("CHUNK_SIZE", "500")
    settings = Settings(_env_file=None)

    assert settings.chunk_size == 500


def test_require_api_key_fails_clearly_when_missing():
    settings = Settings(_env_file=None)

    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        settings.require_api_key()
