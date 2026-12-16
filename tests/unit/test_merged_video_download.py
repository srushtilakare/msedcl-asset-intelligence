"""Tests for survey-level and session-level merged video download and availability reporting."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from backend.app.core.config import settings
from backend.app.database.session import Base, get_db
from backend.app.main import app
from backend.app.repositories import pipeline_repository as repo


@pytest.fixture()
def isolated_api(tmp_path: Path, monkeypatch):
    processed_dir = tmp_path / "processed"
    output_dir = tmp_path / "outputs"
    processed_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(settings, "processed_data_dir", processed_dir)
    monkeypatch.setattr(settings, "output_dir", output_dir)

    db_path = tmp_path / "merged_dl.db"
    engine = create_engine(
        f"sqlite:///{db_path.as_posix()}",
        connect_args={"check_same_thread": False},
    )

    @event.listens_for(engine, "connect")
    def enable_fk(conn, _):
        conn.execute("PRAGMA foreign_keys=ON")

    SessionFactory = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    Base.metadata.create_all(bind=engine)
    monkeypatch.setattr("backend.app.main.SessionLocal", SessionFactory)
    monkeypatch.setattr("backend.app.main.initialize_database", lambda: None)

    def override_get_db():
        db = SessionFactory()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    try:
        yield {
            "session_factory": SessionFactory,
            "processed_dir": processed_dir,
            "output_dir": output_dir,
            "tmp_path": tmp_path,
        }
    finally:
        app.dependency_overrides.pop(get_db, None)
        engine.dispose()


def _create_survey(SessionFactory, tmp_path: Path) -> str:
    src_dir = tmp_path / "raw_survey"
    src_dir.mkdir(parents=True, exist_ok=True)
    with SessionFactory() as db:
        run = repo.ensure_cli_survey_run(
            db,
            substation_name="Merged Sub",
            feeder_name="Merged Fdr",
            network_type="HT",
            survey_name="Merged Video Survey",
            source_folder=str(src_dir),
        )
        return run.id


def test_merged_video_download_single_session_and_status_endpoints(isolated_api):
    processed_dir = isolated_api["processed_dir"]
    survey_id = _create_survey(isolated_api["session_factory"], isolated_api["tmp_path"])

    s_dir = processed_dir / survey_id / "sessions" / "session_001" / "video"
    s_dir.mkdir(parents=True, exist_ok=True)
    merged_bytes = b"\x00\x00\x00\x18ftypmp42merged-payload"
    (s_dir / "merged_video.mp4").write_bytes(merged_bytes)
    (processed_dir / survey_id / "manifests").mkdir(parents=True, exist_ok=True)
    (processed_dir / survey_id / "manifests" / "session_manifest.json").write_text(
        json.dumps({"session_count": 1, "sessions": [{"session_id": "session_001", "clips": []}]}),
        encoding="utf-8",
    )

    with TestClient(app) as client:
        live = client.get(f"/api/v1/surveys/{survey_id}/live-inference")
        assert live.status_code == 200
        assert live.json()["merged_video_available"] is True
        assert live.json()["merged_video_download_url"].endswith(
            f"/surveys/{survey_id}/merged-video/download"
        )
        assert len(live.json()["merged_video_sessions"]) == 1

        av_status = client.get(f"/api/v1/surveys/{survey_id}/annotated-video/status")
        assert av_status.status_code == 200
        assert av_status.json()["merged_video_available"] is True

        dl = client.get(f"/api/v1/surveys/{survey_id}/merged-video/download")
        assert dl.status_code == 200
        assert dl.headers["content-type"].startswith("video/mp4")
        assert dl.content == merged_bytes

        sess_dl = client.get(
            f"/api/v1/surveys/{survey_id}/sessions/session_001/download/merged_video"
        )
        assert sess_dl.status_code == 200
        assert sess_dl.content == merged_bytes


def test_merged_video_download_logical_single_clip_and_multi_session_zip(isolated_api):
    processed_dir = isolated_api["processed_dir"]
    tmp_path = isolated_api["tmp_path"]
    survey_id = _create_survey(isolated_api["session_factory"], tmp_path)

    clip_1 = tmp_path / "raw_survey" / "DJI_0001.MP4"
    clip_1_bytes = b"\x00\x00\x00\x18ftypmp42clip-one"
    clip_1.write_bytes(clip_1_bytes)

    s1_vid = processed_dir / survey_id / "sessions" / "session_001" / "video"
    s1_vid.mkdir(parents=True, exist_ok=True)
    (s1_vid / "video_merge_report.json").write_text(
        json.dumps(
            {
                "mode": "logical_timeline",
                "clip_offsets": [{"clip_index": 1, "video_path": str(clip_1)}],
            }
        ),
        encoding="utf-8",
    )

    s2_vid = processed_dir / survey_id / "sessions" / "session_002" / "video"
    s2_vid.mkdir(parents=True, exist_ok=True)
    s2_bytes = b"\x00\x00\x00\x18ftypmp42session-two"
    (s2_vid / "merged_video.mp4").write_bytes(s2_bytes)

    (processed_dir / survey_id / "manifests").mkdir(parents=True, exist_ok=True)
    (processed_dir / survey_id / "manifests" / "session_manifest.json").write_text(
        json.dumps(
            {
                "session_count": 2,
                "sessions": [
                    {
                        "session_id": "session_001",
                        "clips": [{"clip_index": 1, "video_path": str(clip_1)}],
                    },
                    {"session_id": "session_002", "clips": []},
                ],
            }
        ),
        encoding="utf-8",
    )

    with TestClient(app) as client:
        sessions_resp = client.get(f"/api/v1/surveys/{survey_id}/sessions")
        assert sessions_resp.status_code == 200
        s1_info = sessions_resp.json()["sessions"][0]
        assert s1_info["merged_video_available"] is False
        assert s1_info["merged_video_downloadable"] is True

        # Single-clip logical session download returns source clip without requiring duplication
        s1_dl = client.get(
            f"/api/v1/surveys/{survey_id}/sessions/session_001/download/merged_video"
        )
        assert s1_dl.status_code == 200
        assert s1_dl.content == clip_1_bytes

        # Multi-session survey download returns a ZIP containing all session MP4s
        zip_dl = client.get(f"/api/v1/surveys/{survey_id}/merged-video/download")
        assert zip_dl.status_code == 200
        assert zip_dl.headers["content-type"].startswith("application/zip")
        with zipfile.ZipFile(io.BytesIO(zip_dl.content), "r") as zf:
            assert sorted(zf.namelist()) == [
                "session_001_merged_video.mp4",
                "session_002_merged_video.mp4",
            ]
            assert zf.read("session_001_merged_video.mp4") == clip_1_bytes
            assert zf.read("session_002_merged_video.mp4") == s2_bytes
