"""Static checks on the Docker files (no Docker daemon needed)."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_lines(name: str) -> list[str]:
    return [line.strip() for line in (ROOT / name).read_text(encoding="utf-8").splitlines()]


def test_dockerignore_excludes_secrets_and_data() -> None:
    lines = read_lines(".dockerignore")
    for entry in (".env", ".env.*", ".venv", ".git", "data"):
        assert entry in lines


def test_dockerfile_runs_as_non_root_and_copies_selectively() -> None:
    lines = read_lines("Dockerfile")
    users = [line for line in lines if line.startswith("USER ")]
    assert users and users[-1] != "USER root"
    assert not any(line.startswith("COPY . ") for line in lines)


def test_compose_mounts_data_and_points_ui_at_api() -> None:
    lines = read_lines("docker-compose.yml")
    assert "- ./data:/app/data" in lines
    assert "API_URL: http://api:8000" in lines
