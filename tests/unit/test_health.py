
from fastapi.testclient import TestClient

from backend.app.main import app


def test_root_endpoint():
    with TestClient(app) as client:
        response = client.get("/")

        assert response.status_code == 200
        assert "version" in response.json()


def test_health_endpoint():
    with TestClient(app) as client:
        response = client.get("/api/v1/health")

        assert response.status_code == 200

        data = response.json()

        assert data["status"] in ["healthy", "degraded"]
        assert "application" in data
        assert "dependencies" in data
        assert "ffmpeg" in data["dependencies"]
        assert "ffprobe" in data["dependencies"]


def test_health_dependencies_ready(monkeypatch):
    monkeypatch.setattr(
        "backend.app.api.health.shutil.which",
        lambda executable: executable,
    )

    with TestClient(app) as client:
        response = client.get("/api/v1/health")

        assert response.json()["status"] == "healthy"


def test_health_missing_dependencies(monkeypatch):
    monkeypatch.setattr(
        "backend.app.api.health.shutil.which",
        lambda executable: None,
    )

    with TestClient(app) as client:
        response = client.get("/api/v1/health")

        assert response.json()["status"] == "degraded"
