"""Hard negative mining dataset preparation utility.

Prepares clean manifests and directories under `experiments/hard_negative_mining/`
without treating unreviewed heuristic suspicions as confirmed negatives or marking frames
containing genuine poles as empty background frames.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sqlalchemy import select
from sqlalchemy.orm import selectinload

from backend.app.core.config import settings
from backend.app.database.models import PhysicalAsset
from backend.app.database.session import SessionLocal


HARD_NEGATIVE_CATEGORIES = (
    "trees_vegetation",
    "houses_rooftops",
    "roads_shadows",
    "vehicles",
    "pipes_cables",
    "railings",
    "other_non_electrical",
)


def normalize_negative_category(raw_cat: str | None) -> str:
    val = str(raw_cat or "").strip().lower()
    if not val:
        return "other_non_electrical"
    if any(k in val for k in ("tree", "vegetat", "foliage", "bush", "leaf", "shrub")):
        return "trees_vegetation"
    if any(k in val for k in ("house", "rooftop", "roof", "building", "wall")):
        return "houses_rooftops"
    if any(k in val for k in ("road", "shadow", "pavement", "asphalt")):
        return "roads_shadows"
    if any(k in val for k in ("truck", "vehicle", "car", "van", "bus", "auto", "bike")):
        return "vehicles"
    if any(k in val for k in ("pipe", "cable", "wire", "plumbing", "conduit")):
        return "pipes_cables"
    if any(k in val for k in ("railing", "fence", "guardrail", "balustrade")):
        return "railings"
    return val if val in HARD_NEGATIVE_CATEGORIES else "other_non_electrical"


def prepare_hard_negative_mining(
    survey_id: str,
    *,
    audit_csv: Path | None = None,
    fp_jsonl: Path | None = None,
    output_root: Path | None = None,
) -> dict[str, Any]:
    out_root = output_root or (settings.project_root / "experiments" / "hard_negative_mining")
    dirs = {
        "candidate_negatives": out_root / "candidate_negatives",
        "confirmed_negatives": out_root / "confirmed_negatives",
        "confirmed_positives": out_root / "confirmed_positives",
        "source_frames": out_root / "source_frames",
        "manifests": out_root / "manifests",
        "reports": out_root / "reports",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    for cat in HARD_NEGATIVE_CATEGORIES:
        (dirs["confirmed_negatives"] / cat).mkdir(parents=True, exist_ok=True)

    survey_dir = settings.processed_data_dir / survey_id
    tracks_path = survey_dir / "tracks" / "session_001_tracks.json"
    tracks = json.loads(tracks_path.read_text(encoding="utf-8")) if tracks_path.is_file() else []
    tmap = {int(t["track_id"]): t for t in tracks}

    manual_rows: dict[str, dict[str, str]] = {}
    if audit_csv is not None and audit_csv.is_file():
        with audit_csv.open("r", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                manual_rows[str(row["asset_id"])] = row

    suspected_codes: dict[str, dict[str, Any]] = {}
    if fp_jsonl is not None and fp_jsonl.is_file():
        for line in fp_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                for oc in obj.get("original_asset_codes") or [obj.get("asset_id")]:
                    if oc:
                        suspected_codes[str(oc)] = obj

    manifest_rows: list[dict[str, Any]] = []
    counts = {"candidate_negatives": 0, "confirmed_negatives": 0, "confirmed_positives": 0, "frames_preserved": 0}
    neg_category_counts: dict[str, int] = {cat: 0 for cat in HARD_NEGATIVE_CATEGORIES}
    copied_frames: set[str] = set()

    with SessionLocal() as db:
        db_assets = list(
            db.scalars(
                select(PhysicalAsset)
                .where(PhysicalAsset.survey_run_id == survey_id)
                .options(selectinload(PhysicalAsset.review_records))
                .order_by(PhysicalAsset.asset_code)
            ).all()
        )
        for a in db_assets:
            m_row = manual_rows.get(a.asset_code, {})
            is_gen = str(m_row.get("is_genuine_pole") or "").strip().lower()
            fp_cat = str(
                m_row.get("false_positive_category")
                or m_row.get("false_positive_type")
                or ""
            ).strip()
            latest_rev = sorted(a.review_records, key=lambda r: r.created_at)[-1] if a.review_records else None
            rev_dec = latest_rev.decision.lower() if latest_rev else ""
            if not fp_cat and latest_rev is not None and getattr(latest_rev, "false_positive_category", None):
                fp_cat = str(latest_rev.false_positive_category).strip()

            split_bucket: str | None = None
            review_status = "unreviewed"
            norm_neg_cat: str | None = None
            if rev_dec in {"rejected", "reject_non_pole"} or is_gen in {"false", "no", "0"}:
                split_bucket = "confirmed_negatives"
                review_status = "manually_confirmed_negative"
                norm_neg_cat = normalize_negative_category(fp_cat)
            elif rev_dec in {"approved", "corrected", "confirm_pole"} or is_gen in {"true", "yes", "1"}:
                split_bucket = "confirmed_positives"
                review_status = "manually_confirmed_positive"
            elif a.asset_code in suspected_codes:
                split_bucket = "candidate_negatives"
                review_status = "unreviewed_automatic_suspicion"

            if split_bucket is None:
                continue

            tids = json.loads(a.supporting_track_ids_json or "[]")
            obs = [o for tid in tids if tid in tmap for o in tmap[tid].get("observations", [])]
            best_obs = max(obs, key=lambda o: float(o["detection_confidence"])) if obs else None
            crop_src = Path(a.classification_image_path) if (a.classification_image_path and Path(a.classification_image_path).is_file()) else None
            if crop_src is None and best_obs and best_obs.get("crop_path") and Path(best_obs["crop_path"]).is_file():
                crop_src = Path(best_obs["crop_path"])

            saved_crop: str | None = None
            if crop_src is not None:
                dst_dir = (
                    dirs["confirmed_negatives"] / norm_neg_cat
                    if (split_bucket == "confirmed_negatives" and norm_neg_cat)
                    else dirs[split_bucket]
                )
                dst_dir.mkdir(parents=True, exist_ok=True)
                dst = dst_dir / f"{survey_id[:8]}_{a.asset_code}_{crop_src.name}"
                shutil.copy2(crop_src, dst)
                saved_crop = str(dst)

            ev_frame = best_obs.get("evidence_frame_path") if best_obs else None
            saved_frame: str | None = None
            if ev_frame and Path(ev_frame).is_file():
                f_dst = dirs["source_frames"] / f"{survey_id[:8]}_{Path(ev_frame).name}"
                if str(f_dst) not in copied_frames:
                    shutil.copy2(ev_frame, f_dst)
                    copied_frames.add(str(f_dst))
                    counts["frames_preserved"] += 1
                saved_frame = str(f_dst)

            counts[split_bucket] += 1
            if norm_neg_cat is not None:
                neg_category_counts[norm_neg_cat] = neg_category_counts.get(norm_neg_cat, 0) + 1
            manifest_rows.append(
                {
                    "survey_id": survey_id,
                    "asset_code": a.asset_code,
                    "dataset_bucket": split_bucket,
                    "review_status": review_status,
                    "false_positive_category": norm_neg_cat or fp_cat or (suspected_codes.get(a.asset_code, {}).get("suspected_category_hint") or ""),
                    "source_video": Path(a.source_video).name if a.source_video else "",
                    "frame_index": a.global_frame_index,
                    "bounding_box": json.dumps(best_obs["bounding_box"]) if best_obs else "",
                    "detector_confidence": round(float(a.detection_confidence or 0.0), 4),
                    "original_crop_path": str(crop_src) if crop_src else "",
                    "exported_crop_path": saved_crop or "",
                    "source_frame_path": saved_frame or "",
                    "co_occurring_pole_annotation_note": (
                        "Verify all genuine poles in source_frame_path before using frame for training; "
                        "never treat mixed-object frames as empty negatives."
                    ),
                }
            )

    manifest_csv = dirs["manifests"] / "hard_negative_mining_manifest.csv"
    fields = [
        "survey_id",
        "asset_code",
        "dataset_bucket",
        "review_status",
        "false_positive_category",
        "source_video",
        "frame_index",
        "bounding_box",
        "detector_confidence",
        "original_crop_path",
        "exported_crop_path",
        "source_frame_path",
        "co_occurring_pole_annotation_note",
    ]
    with manifest_csv.open("w", newline="", encoding="utf-8") as handle:
        w = csv.DictWriter(handle, fieldnames=fields)
        w.writeheader()
        for r in manifest_rows:
            w.writerow(r)

    rep = {
        "survey_id": survey_id,
        "output_root": str(out_root),
        "manifest_csv": str(manifest_csv),
        "counts": counts,
        "confirmed_negative_categories": list(HARD_NEGATIVE_CATEGORIES),
        "confirmed_negative_category_counts": neg_category_counts,
        "safety_note": (
            "Unreviewed suspected false positives stay strictly in candidate_negatives/. "
            "Only manually confirmed non-pole detections enter confirmed_negatives/<category>/."
        ),
    }
    (dirs["reports"] / "hard_negative_summary.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare hard-negative mining dataset manifest safely without auto-labeling unreviewed crops as negatives.")
    parser.add_argument("--survey-id", required=True)
    parser.add_argument("--audit-csv", type=Path, default=None)
    parser.add_argument("--fp-jsonl", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=None)
    args = parser.parse_args()

    res = prepare_hard_negative_mining(
        args.survey_id,
        audit_csv=args.audit_csv,
        fp_jsonl=args.fp_jsonl,
        output_root=args.output_root,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
