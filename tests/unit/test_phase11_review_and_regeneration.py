"""Phase 11 unit tests: manual review audit trail, unrelated flag preservation, and safe image switch."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from backend.app.database.models import PhysicalAsset, SelectedObservation
from backend.app.database.session import Base
from backend.app.repositories import pipeline_repository as repo


@pytest.fixture()
def review_db(tmp_path: Path):
    db_file = tmp_path / "rev.db"
    engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})

    @event.listens_for(engine, "connect")
    def _fk_on(conn, _):
        cur = conn.cursor()
        cur.execute("PRAGMA foreign_keys=ON;")
        cur.close()

    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    yield SessionLocal, tmp_path
    engine.dispose()


def test_review_preserves_unrelated_flags_and_switches_image_safely(review_db):
    SessionLocal, tmp_path = review_db
    proc_root = tmp_path / "processed"
    out_root = tmp_path / "outputs"

    with SessionLocal() as db:
        run = repo.ensure_cli_survey_run(
            db,
            substation_name="Rev Sub",
            feeder_name="Rev Fdr",
            network_type="HT",
            survey_name="Rev Survey",
            source_folder=str(tmp_path),
            substation_code="RS01",
            feeder_code="RF01",
        )
        asset_dir = proc_root / run.id / "assets" / "POLE-0001"
        asset_dir.mkdir(parents=True, exist_ok=True)
        orig_p = asset_dir / "full_view.jpg"
        alt_p = proc_root / run.id / "crops" / "frame_25.jpg"
        alt_p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(orig_p), np.full((300, 110, 3), 100, dtype=np.uint8))
        cv2.imwrite(str(alt_p), np.full((320, 120, 3), 160, dtype=np.uint8))

        (asset_dir / "evidence.json").write_text(
            json.dumps(
                {
                    "internal_asset_id": "pole_int_0001",
                    "phase5a_full_pole_candidates": [
                        {"frame_index": 10, "crop_path": str(orig_p), "quality_score": 0.70},
                        {"frame_index": 25, "crop_path": str(alt_p), "quality_score": 0.88},
                    ],
                }
            ),
            encoding="utf-8",
        )

        pa = PhysicalAsset(
            survey_run_id=run.id,
            asset_code="POLE-0001",
            association_status="uncertain_identity",
            predicted_class="11kv_pole",
            detection_confidence=0.88,
            classification_confidence=0.61,
            latitude=None,
            longitude=None,
            coordinate_status="requires_review",
            coordinate_method="neighbouring_gps_consistency",
            classification_image_path=str(orig_p),
            review_required=True,
            review_reason="Coordinate telemetry missing; Identity uncertain",
        )
        db.add(pa)
        db.flush()
        db.add(
            SelectedObservation(
                physical_asset_id=pa.id,
                view_type="classification_view",
                frame_index=10,
                source_frame_index=10,
                timestamp_ms=333.0,
                playback_timestamp="00:00:00.333",
                source_video="clip1.mp4",
                bbox_json="[10, 10, 120, 310]",
                detection_confidence=0.88,
                suitability_score=0.70,
                selection_method="phase5a",
                image_path=str(orig_p),
            )
        )
        db.commit()

        # 1. Invalid PSJ material spelling blocked
        with pytest.raises(ValueError, match="Invalid pole material"):
            repo.record_manual_review(
                db, pa.id, reviewer="eng", decision="corrected", reviewed_material="PSJ"
            )

        # 2. Class + Material + Alternative Frame correction WITHOUT verifying coordinates
        rev = repo.record_manual_review(
            db,
            pa.id,
            reviewer="eng1",
            decision="corrected",
            reviewed_class="ht_lt_composite",
            reviewed_material="PSC",
            reviewed_classification_view_frame=25,
            notes="Composite + switch to frame 25",
            processed_root=proc_root,
        )
        db.refresh(pa)
        assert pa.predicted_class == "ht_lt_composite"
        assert pa.pole_material == "psc"
        assert "manual_f25" in str(pa.classification_image_path)
        assert orig_p.is_file()  # Canonical full_view.jpg preserved untouched!
        # Unrelated coordinate & identity review flags MUST stay intact!
        assert pa.review_required is True
        assert "Coordinate status remains 'requires_review'" in str(pa.review_reason)
        assert "Identity status remains 'uncertain_identity'" in str(pa.review_reason)
        assert "class:11kv_pole->ht_lt_composite" in str(rev.notes)

        # 3. Export under approved_only excludes asset while unresolved, draft includes it
        res_draft = repo.regenerate_exports_from_db(
            db, run.id, outputs_root=out_root, processed_root=proc_root, export_policy="draft_include_proposed"
        )
        assert res_draft["validation_report"]["excel_row_counts_by_category"]["HTLT"] == 1
        res_app = repo.regenerate_exports_from_db(
            db, run.id, outputs_root=out_root, processed_root=proc_root, export_policy="approved_only"
        )
        assert res_app["validation_report"]["excel_row_counts_by_category"]["HTLT"] == 0

        # 4. Explicit approval with verified coords clears review cleanly
        repo.record_manual_review(
            db,
            pa.id,
            reviewer="eng1",
            decision="approved",
            reviewed_latitude=19.8375,
            reviewed_longitude=75.8695,
            notes="Coords verified via DGPS map",
            processed_root=proc_root,
        )
        db.refresh(pa)
        assert pa.review_required is False
        assert pa.coordinate_status == "verified"
        res_app2 = repo.regenerate_exports_from_db(
            db, run.id, outputs_root=out_root, processed_root=proc_root, export_policy="approved_only"
        )
        assert res_app2["validation_report"]["excel_row_counts_by_category"]["HTLT"] == 1
