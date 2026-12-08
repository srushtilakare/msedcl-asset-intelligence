"""Phase 1 Controlled Real-Footage Mini Benchmark & Hard-Negative Candidate Prep.

Non-destructive: reads 6 specific 4K frames from existing local Itwara videos into
`experiments/phase1_benchmark/` without running any full survey or touching `data/msedcl.db`.
Compares Strategy A (strict 0.50), Strategy B (two-stage 0.25 collect / 0.50 accept),
resolutions 640 / 960 / 1280, and targeted SAHI overlapping tiled recovery.
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.engines.detection.pole_detector import (
    PoleDetectorEngine,
    classify_detection_confidence_tier,
)
from backend.app.engines.detection.selective_inference import (
    generate_tile_grid,
    reconcile_same_frame_detections,
)
from backend.app.engines.models.registry import ModelRegistry


BENCHMARK_FRAMES = [
    {
        "case_id": "clear_nearby_and_moderate",
        "category": "clear_nearby_plus_moderate",
        "video": "data/raw/Itwara/DJI_20261015120334_0274_D.MP4",
        "source_frame_index": 0,
        "notes": "Contains clear nearby pole plus moderate-confidence secondary pole",
    },
    {
        "case_id": "moderate_partial_and_weak",
        "category": "moderate_and_partial_tree_cover",
        "video": "data/raw/Itwara/DJI_20261015120337_0275_D.MP4",
        "source_frame_index": 111,
        "notes": "Contains moderate confidence candidate near vegetation",
    },
    {
        "case_id": "distant_small_pole",
        "category": "distant_small_pole",
        "video": "data/raw/Itwara/DJI_20261015121735_0327_D.MP4",
        "source_frame_index": 621,
        "notes": "Contains small distant pole bounding box (<0.4% area on 4K frame)",
    },
    {
        "case_id": "distant_moderate_pole",
        "category": "distant_small_moderate_pole",
        "video": "data/raw/Itwara/DJI_20261015122732_0354_D.MP4",
        "source_frame_index": 365,
        "notes": "Small distant pole around 0.68 confidence",
    },
    {
        "case_id": "suspicious_rooftop_clutter",
        "category": "vehicles_rooftops_pipes_clutter",
        "video": "data/raw/Itwara/DJI_20261015122827_0358_D.MP4",
        "source_frame_index": 642,
        "notes": "Frame with high-confidence suspicious non-pole candidate (POLE-0174 / rooftop pipe/cable)",
    },
    {
        "case_id": "zero_det_coverage_frame",
        "category": "selected_zero_detection_coverage",
        "video": "data/raw/Itwara/DJI_20261015120431_0279_D.MP4",
        "source_frame_index": 31,
        "notes": "Primary coverage frame with 0 cached detections tested for missed poles in tiled vs full-frame pass",
    },
]


def _extract_frame(video_path: Path, frame_idx: int):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed opening video: {video_path}")
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, bgr = cap.read()
        if not ok or bgr is None:
            raise RuntimeError(f"Failed reading frame {frame_idx} from {video_path}")
        return bgr
    finally:
        cap.release()


def _summarize_tiers(confs: list[float]) -> dict[str, int]:
    tiers = [classify_detection_confidence_tier(c, acceptance_threshold=0.50, strong_threshold=0.70, collection_threshold=0.25, support_threshold=0.35) for c in confs]
    return {
        "total_collected": len(confs),
        "accepted_ge_0_50": sum(1 for c in confs if c >= 0.50),
        "strong_ge_0_70": sum(1 for t in tiers if t["confidence_band"] == "strong"),
        "moderate_0_50_to_0_70": sum(1 for t in tiers if t["confidence_band"] == "moderate"),
        "weak_0_25_to_0_50": sum(1 for t in tiers if t["confidence_band"] == "weak"),
    }


def main() -> int:
    out_root = PROJECT_ROOT / "experiments" / "phase1_benchmark"
    frames_dir = out_root / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    loaded_frames: list[tuple[dict[str, Any], Any, Path]] = []
    for idx, spec in enumerate(BENCHMARK_FRAMES):
        vpath = PROJECT_ROOT / spec["video"]
        bgr = _extract_frame(vpath, int(spec["source_frame_index"]))
        fpath = frames_dir / f"{idx + 1:02d}_{spec['case_id']}_f{spec['source_frame_index']}.jpg"
        cv2.imwrite(str(fpath), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        h, w = bgr.shape[:2]
        spec_out = {**spec, "frame_path": str(fpath), "resolution": f"{w}x{h}"}
        loaded_frames.append((spec_out, bgr, fpath))

    # Write ground-truth label template for this controlled 6-frame benchmark
    with (out_root / "benchmark_labels_template.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=[
                "case_id",
                "category",
                "video",
                "source_frame_index",
                "resolution",
                "frame_path",
                "manual_pole_count",
                "has_small_distant_pole",
                "has_occluded_pole",
                "non_pole_objects_present",
                "reviewer_notes",
            ],
        )
        w.writeheader()
        for spec_out, _, _ in loaded_frames:
            w.writerow(
                {
                    "case_id": spec_out["case_id"],
                    "category": spec_out["category"],
                    "video": spec_out["video"],
                    "source_frame_index": spec_out["source_frame_index"],
                    "resolution": spec_out["resolution"],
                    "frame_path": spec_out["frame_path"],
                    "manual_pole_count": "",
                    "has_small_distant_pole": "",
                    "has_occluded_pole": "",
                    "non_pole_objects_present": "",
                    "reviewer_notes": spec_out["notes"],
                }
            )

    reg = ModelRegistry(device="cpu")
    avail = reg.check_availability()
    if avail.get("models", {}).get("pole_detector", {}).get("status") != "available":
        print("pole_detector unavailable; wrote frame manifest and template only.")
        return 0

    adapter = reg.get_detector()
    configs = [
        ("strategyA_strict_640", 640, "strict_inference", 0.50, 0.50),
        ("strategyA_strict_960", 960, "strict_inference", 0.50, 0.50),
        ("strategyA_strict_1280", 1280, "strict_inference", 0.50, 0.50),
        ("strategyB_twostage_1280", 1280, "two_stage_collect", 0.25, 0.50),
    ]

    summary_rows: list[dict[str, Any]] = []
    per_frame_details: list[dict[str, Any]] = []

    for label, imgsz, filt_mode, collect_c, accept_c in configs:
        eng = PoleDetectorEngine(
            adapter,
            conf_threshold=accept_c,
            acceptance_threshold=accept_c,
            strong_threshold=0.70,
            candidate_collection_threshold=collect_c,
            support_threshold=0.35,
            filtering_mode=filt_mode,
            imgsz=imgsz,
        )
        t0 = time.perf_counter()
        all_confs: list[float] = []
        frame_rows: list[dict[str, Any]] = []
        for idx, (spec_out, bgr, _) in enumerate(loaded_frames):
            tf0 = time.perf_counter()
            recs = eng.detect_frame(
                bgr,
                global_frame_index=idx,
                source_frame_index=int(spec_out["source_frame_index"]),
                timestamp_ms=float(idx * 1000),
                playback_timestamp=f"00:00:{idx:02d}.000",
                source_video=Path(spec_out["video"]).name,
            )
            dt_ms = round((time.perf_counter() - tf0) * 1000.0, 1)
            confs = [float(r.detection_confidence) for r in recs]
            weak_rej = [float(x["confidence"]) for x in eng.last_rejected_candidates if x.get("confidence") is not None and 0.25 <= float(x["confidence"]) < accept_c]
            collected_confs = confs + weak_rej if filt_mode == "two_stage_collect" else confs
            all_confs.extend(collected_confs)
            frame_rows.append(
                {
                    "case_id": spec_out["case_id"],
                    "latency_ms": dt_ms,
                    "accepted_ge_0_50": [round(float(r.detection_confidence), 4) for r in recs if r.acceptance_status == "accepted"],
                    "support_or_weak": [round(c, 4) for c in collected_confs if c < accept_c],
                }
            )
        wall_s = round(time.perf_counter() - t0, 3)
        tier_stats = _summarize_tiers(all_confs)
        summary_rows.append(
            {
                "config_id": label,
                "imgsz": imgsz,
                "filtering_mode": filt_mode,
                "model_inference_conf": eng.inference_conf_threshold,
                "acceptance_conf": accept_c,
                "wall_seconds_total": wall_s,
                "mean_ms_per_frame": round((wall_s * 1000.0) / len(loaded_frames), 1),
                **tier_stats,
            }
        )
        per_frame_details.append({"config_id": label, "frames": frame_rows})
        print(f"{label:<26} | time={wall_s:.2f}s ({round(wall_s*1000/len(loaded_frames),1)} ms/f) | stats={tier_stats}")

    # Targeted tiled recovery test on the 2 distant/zero-det 4K frames
    tiled_eng = PoleDetectorEngine(
        adapter,
        conf_threshold=0.50,
        acceptance_threshold=0.50,
        strong_threshold=0.70,
        candidate_collection_threshold=0.25,
        support_threshold=0.35,
        filtering_mode="two_stage_collect",
        imgsz=1280,
    )
    targeted_indices = [2, 5]  # distant_small_pole & zero_det_coverage_frame
    t_tile0 = time.perf_counter()
    tiled_results: list[dict[str, Any]] = []
    for idx in targeted_indices:
        spec_out, bgr, _ = loaded_frames[idx]
        h, w = bgr.shape[:2]
        grid = generate_tile_grid(w, h, tile_width=1280, tile_height=1280, overlap_x=0.20, overlap_y=0.20)
        tres = tiled_eng.detect_tiled_raw(
            bgr,
            tile_width=1280,
            tile_height=1280,
            overlap_x=0.20,
            overlap_y=0.20,
            tile_conf_threshold=0.50,
            tile_imgsz=1280,
            max_tiles=min(6, len(grid)),
        )
        recon = reconcile_same_frame_detections(tres["candidates"], min_confidence=0.35)
        cons = recon["consolidated_candidates"]
        tiled_results.append(
            {
                "case_id": spec_out["case_id"],
                "grid_tiles": len(grid),
                "tiles_processed": tres["tiles_processed"],
                "raw_tile_candidates": len(tres["candidates"]),
                "reconciled_candidates": len(cons),
                "accepted_ge_0_50": [round(float(c["confidence"]), 4) for c in cons if float(c["confidence"]) >= 0.50],
                "weak_support_0_35_to_0_50": [round(float(c["confidence"]), 4) for c in cons if 0.35 <= float(c["confidence"]) < 0.50],
                "suppressed_tile_duplicates": recon["diagnostics"]["suppressed_duplicate_count"],
            }
        )
    tiled_wall_s = round(time.perf_counter() - t_tile0, 3)
    print(f"targeted_sahi_tiled_2frames | time={tiled_wall_s:.2f}s | {tiled_results}")

    payload = {
        "benchmark_frames": [f[0] for f in loaded_frames],
        "strategy_comparison": summary_rows,
        "per_frame_details": per_frame_details,
        "targeted_tiled_recovery": {
            "target_cases": [loaded_frames[i][0]["case_id"] for i in targeted_indices],
            "wall_seconds_total": tiled_wall_s,
            "mean_ms_per_tiled_frame": round((tiled_wall_s * 1000.0) / len(targeted_indices), 1),
            "results": tiled_results,
        },
        "note": "Controlled 6-frame benchmark using RT-detr-best.pt on CPU without running full survey.",
    }
    (out_root / "benchmark_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved benchmark results to {out_root / 'benchmark_results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
