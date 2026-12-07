# Runtime Confidence Enforcement, Non-Pole Rejection & Physical Asset Deduplication Fix

## 1. Executive Summary & Root Cause of `Itwara_retest(conf logic)`

Forensic inspection of `Itwara_retest(conf logic)` (`survey_run_id`: `4b560ab0-1021-4b5a-b9d4-60ba6732e6dd`, job `ee15a65f-58a8-49de-9f63-b2a6cc7d2738`) in `data/msedcl.db`, `detection_coverage_report.json`, `tracking_quality_report.json`, `physical_asset_grouping_report.json`, and `final_exports/reports/export_validation_report.json` established **two compounding runtime configuration failures**:

1. **`.env` Runtime Override Kept Acceptance Threshold at `0.25`**:
   - Although Python `Settings` defaults had been raised to `0.60`, `c:\Users\srush\OneDrive\Desktop\msedcl-asset-intelligence\.env` still contained `DETECTION_CONFIDENCE_THRESHOLD=0.25`.
   - Because `Settings.model_config` loads `.env`, `/api/v1/settings` sent `detection_confidence_threshold = 0.25` to `ProcessingConfigPanel.tsx`, and the job executed with `effective_acceptance_threshold = 0.25`.
   - Worse, `pipeline_orchestrator.py` set `tracker_high_conf_threshold = 0.25` while `tracker_low_conf_threshold = 0.35`. Every raw RT-DETR detection `>= 0.25` (`578 / 578`, `filtered_low_confidence_detections = 0`) initialized a new `high_det` track (`isolated_low_confidence_tracks = 0`), completely bypassing `allow_low_confidence_new_tracks = false`.
2. **`accuracy_profile = "baseline"` Disabled Same-Frame & Multi-View Deduplication**:
   - The job ran under `accuracy_profile = "baseline"` with `tracker_suppress_same_frame_duplicates = False`, `tracker_enable_camera_motion_compensation = False`, `tracklet_association_enabled = False`, and `asset_grouping_auto_merge_enabled = False`.
   - Consequently, overlapping concentric RT-DETR boxes on the same frame spawned simultaneous split tracks with hard `simultaneous_observation_conflict` pairs, blocking downstream deduplication.

### Process & Runtime Environment Check
- At verification time, `Get-Process` / `Get-NetTCPConnection` confirmed no stale FastAPI or Next.js processes were listening on ports `3000`, `8000`, or `8001`.
- Database `data/msedcl.db` (`192` assets in `1c8adfaa-374d-4629-88a6-0341bb52cd9c` and `177` assets in `4b560ab0-1021-4b5a-b9d4-60ba6732e6dd`) was **not mutated** during this update.

---

## 2. Specific Forensic Findings (`4b560ab0-1021-4b5a-b9d4-60ba6732e6dd`)

Inspection of SQLite rows, track histories, and visual crops (`POLE-0001..0015`, `POLE-0135..0148`) established exact explanations and replay dispositions:

| Original DB Asset(s) | Original Det Conf / Frame | Root Cause in Retest Run (`0.25`, Dedup Off) | Disposition in Priority 9 Combined Replay (`P9_F`) |
|---|---|---|---|
| `POLE-0001`, `POLE-0003`, `POLE-0006` | `0.9367` (`gf=150`), `0.4929` (`gf=150`), `0.2606` (`gf=30`) | Same DTC structure split by sub-0.60 boxes & `98.5%` IoU same-frame duplicates at `gf=30` | `POLE-0001` retained as `POLE-0001` (`obs=5`, `det=0.9476`, `supported_pole_candidate`); `POLE-0003` & `POLE-0006` dropped/suppressed (`<0.60` / same-frame dup) |
| `POLE-0008`, `POLE-0009`, `POLE-0010` | `0.5275`, `0.4121`, `0.2569` (`gf=390`, `sf=1`) | Concentric overlapping RT-DETR boxes on identical frame; all `< 0.60` | All 3 dropped/suppressed cleanly (`<0.60` + same-frame dup) |
| `POLE-0135`, `POLE-0136` | `0.5124`, `0.5037` (`gf=1859`, `sf=161`) | Rooftop pipes/cables; IoU `0.88` on same frame; both `< 0.60` | Dropped/suppressed cleanly (`<0.60` + same-frame dup) |
| `POLE-0141` | `0.5671` (`gf=2398`, `sf=700`, `cc=0.687`) | Circular non-pole structure (drum/tank lid) accepted at `< 0.60` | Dropped (`< 0.60`); synthetic circular verifier check confirms `circular_non_pole_structure_cue` |
| `POLE-0138`, `POLE-0140` | `0.4913` (`gf=2308`), `0.3690` (`gf=2368`) | Same genuine LT pole below `0.60` across 1.0s gap | Dropped (`< 0.60` in cache); documented transparently under low-confidence threshold trade-off review |
| `POLE-0146`, `POLE-0148` | `0.9173` (`gf=3567`), `0.7134` (`gf=3327`) | **Same genuine LT pole** split when `det_0003327_02` & `det_0003327_03` overlapped on `gf=3327` (`~0.84` IoU) creating permanent simultaneous conflict | Duplicate `POLE-0148` box suppressed at `gf=3327`; `POLE-0145` & `POLE-0146` consolidated into `POLE-0045` (`obs=13`, `det=0.9223`) |
| `POLE-0015` | `0.9509` (`gf=690`, `cls=dtc 0.5619`) | Genuine utility pole with uncertain close-set `dtc` classification in `LT` workspace | Consolidated with `POLE-0017; POLE-0019` into `POLE-0005` (`obs=16`, `det=0.9554`, `requires_pole_verification`, `susp=0.52`, `review_required=True`) |

**Export Count Reconciliation (`101 LT`, `5 DTC`)**:
`export_validation_report.json` confirmed `export_policy = "draft_include_proposed"`, with `177` candidate DB assets -> `152` included (`46` HT + `101` LT + `5` DTC, all `152` `review_required=True`) and `25` excluded as `unresolved_suspected_false_positive`.

---

## 3. Code & Configuration Changes Made

1. **Runtime Environment & Settings Synchronization**:
   - [`.env`](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/.env): Updated `DETECTION_CONFIDENCE_THRESHOLD=0.60` and explicitly pinned `DETECTION_CANDIDATE_COLLECTION_THRESHOLD=0.25`, `DETECTION_FILTERING_MODE=two_stage_collect`, `TRACKER_HIGH_CONF_THRESHOLD=0.60`, `TRACKER_LOW_CONF_THRESHOLD=0.35`, `TRACKER_ALLOW_LOW_CONFIDENCE_NEW_TRACKS=false`, `TRACKER_SUPPRESS_SAME_FRAME_DUPLICATES=true`, `TRACKER_ENABLE_CAMERA_MOTION_COMPENSATION=true`, `TRACKLET_ASSOCIATION_ENABLED=true`, `ASSET_GROUPING_AUTO_MERGE_ENABLED=true`, and `ACCURACY_PROFILE=balanced`.
   - [`backend/app/core/config.py`](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/backend/app/core/config.py): Aligned defaults (`accuracy_profile="balanced"`, `tracker_suppress_same_frame_duplicates=True`, `tracker_enable_camera_motion_compensation=True`, `tracklet_association_enabled=True`, `asset_grouping_auto_merge_enabled=True`, `verification_min_det_confidence=0.60`).
   - [`backend/app/api/pipeline.py`](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/backend/app/api/pipeline.py): `/api/v1/settings` now exposes `accuracy_profile`, `tracker_suppress_same_frame_duplicates`, `tracklet_association_enabled`, and `asset_grouping_auto_merge_enabled`.
   - [`frontend/types/index.ts`](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/frontend/types/index.ts) & [`frontend/components/processing/ProcessingConfigPanel.tsx`](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/frontend/components/processing/ProcessingConfigPanel.tsx): `FALLBACK_DEFAULTS`, `/settings` hydration, and the `Balanced` preset enable `accuracy_profile: "balanced"`, `tracklet_association_enabled: true`, and `asset_grouping_auto_merge_enabled: true` alongside `detection_confidence_threshold: 0.6`.

2. **Two-Stage Confidence & Final Asset Acceptance Invariants**:
   - [`backend/app/services/pipeline_orchestrator.py`](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/backend/app/services/pipeline_orchestrator.py):
     - Updated `_resolve_effective_config` so `"balanced"` (not just `"experimental_accuracy_improvement"`) enables `tracker_suppress_same_frame_duplicates`, `tracker_enable_camera_motion_compensation`, `tracklet_association_enabled`, and `asset_grouping_auto_merge_enabled`.
     - Enforced `eff_tracker_high = max(eff_accept_thresh, ...)` and passed `allow_low_confidence_new_tracks=bool(...)` explicitly into `ByteTrackStyleTracker`.
     - Enforced final `PhysicalAsset` invariant in `asset_association_and_views`: requires `accepted_observation_count >= 1` and `max_detection_confidence >= eff_accept_thresh` (`0.60`), while retaining accepted tracks whose selected `cls_view` frame happens to be below `0.60`.
     - Persisted `acceptance_metrics` (`acceptance_threshold`, `track_init_confidence`, `max_detection_confidence`, `mean_detection_confidence`, `selected_image_detection_confidence`, `supporting_observation_count`, `accepted_observation_count`, `acceptance_reason`, `association_outcome`) into both `cls_view.evidence` (stored in DB `evidence_json`) and per-asset `evidence.json`.

3. **Same-Frame Deduplication, Visual Similarity & Conflict-Safe Asset Grouping**:
   - [`backend/app/engines/tracking/visual_similarity.py`](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/backend/app/engines/tracking/visual_similarity.py): Added cached crop similarity combining exact MD5 hash, 64-bit dHash perceptual similarity, aligned `64x128` SSIM, and normalized 4-band spatial HSV + Sobel vertical/horizontal embeddings.
   - [`backend/app/engines/tracking/tracker.py`](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/backend/app/engines/tracking/tracker.py): Added parameterizable `same_frame_iou_threshold` passed to `suppress_same_frame_duplicate_detections`.
   - [`backend/app/engines/tracking/candidate_verifier.py`](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/backend/app/engines/tracking/candidate_verifier.py): Added class-compatibility + visual similarity checks in `suppress_same_frame_duplicate_detections`, added `circular_non_pole_structure_cue` and `horizontal_cable_or_pipe_clutter_cue` heuristics without synthetic semantic claims, and exposed 5-state `VERIFICATION_STATUS_LABELS` (`verification_label`).
   - [`backend/app/engines/tracking/asset_associator.py`](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/backend/app/engines/tracking/asset_associator.py): Integrated `compute_crop_pair_similarity` into `_evaluate_group_merge_evidence` as an independent `visual_crop_similarity` factor (never relaxing simultaneous hard conflicts or allowing GPS-only merges), added explicit `association_outcome` (`strongly_supported_same_asset`, `strongly_supported_distinct_assets`, `uncertain_requires_review`), and attached track-level acceptance metadata to `PhysicalPoleAsset`.

4. **Export Safeguards & Hard-Negative Category Scaffolding**:
   - [`backend/app/engines/export/final_export_packager.py`](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/backend/app/engines/export/final_export_packager.py): Kept 115-column unified Excel schema intact and added explicit `policy_label` & `is_draft_deliverable` flags to `export_validation_report.json` and `review/unresolved_assets_summary.json` distinguishing `DRAFT DELIVERABLE (includes unreviewed proposals)` vs `APPROVED DELIVERABLE (reviewed poles only)`.
   - [`scripts/prepare_hard_negative_dataset.py`](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/scripts/prepare_hard_negative_dataset.py): Scaffolded all 7 standardized negative category subdirectories under `confirmed_negatives/` (`trees_vegetation`, `houses_rooftops`, `roads_shadows`, `vehicles`, `pipes_cables`, `railings`, `other_non_electrical`) while isolating unreviewed heuristic suspicions in `candidate_negatives/`.

---

## 4. Cached Replay Validation (`4b560ab0-1021-4b5a-b9d4-60ba6732e6dd`)

Executed non-destructively via `scripts/replay_asset_association.py --survey-id 4b560ab0-1021-4b5a-b9d4-60ba6732e6dd --experiment priority9 --iou-sweep 0.50,0.65,0.80 --threshold-sweep 0.45,0.60,0.70` (artifacts written to `data/processed/4b560ab0-1021-4b5a-b9d4-60ba6732e6dd/reports/replay_experiments/`):

### Priority 9 Incremental Ablation (`P9_A` – `P9_F`)

| Experiment | Raw Dets | Accepted (`>=T`) | Suppressed Same-Frame Dups | Tracks (`1-hit`) | Proposed Assets | Suspicious FP | Coords Valid |
|---|---:|---:|---:|---:|---:|---:|---:|
| `P9_A_current_retest` (`0.25`, no dedup/assoc) | 578 | 578 | 0 | 214 (108) | 162 | 27 | 162 |
| `P9_B_conf_enforced` (`>=0.60` init, `>=0.35` supp) | 578 | 271 | 0 | 73 (22) | 62 | 0 | 62 |
| `P9_C_conf_plus_same_frame_dedup` | 578 | 271 | 78 | 65 (19) | 54 | 0 | 54 |
| `P9_D_conf_plus_temporal_tracking` | 578 | 271 | 78 | 57 (7) | 54 | 0 | 54 |
| `P9_E_conf_plus_asset_dedup` | 578 | 271 | 78 | 57 (7) | 54 | 0 | 54 |
| `P9_F_combined_plus_verification` | 578 | 271 | 78 | 57 (7) | 54 | 1 | 54 |

- **Track Fragmentation Reduction**: `214 -> 57` tracks (`-73.4%`), single-observation tracks `108 -> 7`.
- **Remaining High-Conf Suspected Non-Pole**: `POLE-0053` (orig `POLE-0174`, `det=0.6469`, `cls=33kv_pole 0.3861`) flagged automatically (`suspicion_score=0.79`, `possible_rooftop_pipe_or_cable_heuristic`).
- **Same-Frame Dedup IoU Sweep (`0.50`, `0.65`, `0.80`)**: All three thresholds yielded identical results (`sup_dup=78`, `tracks=57`, `assets=54`, `susp_fp=1`, `coords=54`), confirming RT-DETR same-frame duplicates have high overlap (`>= 0.80` or nested containment).
- **Acceptance Confidence Threshold Sweep**:
  - `T=0.45`: `acc=370`, `filt=208`, `supp=15`, `assets=74`, `pot_missed=48`, `susp_high=2`
  - `T=0.60`: `acc=271`, `filt=307`, `supp=32`, `assets=54`, `pot_missed=67`, `susp_high=1`
  - `T=0.70`: `acc=213`, `filt=365`, `supp=30`, `assets=42`, `pot_missed=80`, `susp_high=0`
- **Limitation**: Precision, recall, and false-positive rate against human ground truth remain unmeasured until human labels are supplied via `--gt-file`.

---

## 5. Automated Verification Results (Post-Final Edit)

- **Backend Full Test Suite** (`.venv\Scripts\python.exe -m pytest tests\unit tests\integration -q`):
  - **142 passed, 0 failed, 0 skipped** in `212.11s` (including new real-orchestrator/FFmpeg/DB/export test file `tests/integration/test_runtime_detection_and_deduplication_e2e.py`).
- **Frontend Checks**:
  - `npx.cmd tsc --noEmit`: passed (`exit 0`).
  - `npm.cmd run lint`: passed (`exit 0`, 10 pre-existing `@next/next/no-img-element` warnings).
  - `node --test tests\frontend.test.mjs`: **5 passed, 0 failed**.

---

## 6. Operator Startup & Short Real-Footage Smoke Test Instructions

To launch both services with updated runtime defaults on Windows:

```powershell
# Terminal 1 — Backend API & Worker (project root)
.venv\Scripts\uvicorn.exe backend.app.main:app --host 127.0.0.1 --port 8000

# Terminal 2 — Frontend UI
cd frontend
npm.cmd run dev
```

After startup:
1. Hard-refresh the browser (`Ctrl+Shift+R`) and verify `ProcessingConfigPanel` defaults to **Detection Confidence Threshold = `0.60`**, **Accuracy Profile = `Balanced`**, with **Tracklet Association** & **Conflict-Safe Physical Grouping** enabled.
2. **Short Real-Footage Smoke Test (without rerunning the full Itwara survey)**: Create a test survey pointing to a staging folder containing **1–2 clips** (e.g., the clip containing `POLE-0146`/`POLE-0148` and `POLE-0008..0010`), run full processing, and verify `detection_coverage_report.json` shows `effective_acceptance_threshold: 0.6`, `effective_track_support_threshold: 0.35`, `allow_low_confidence_new_tracks: false`, `tracking_quality_report.json` shows `isolated_low_confidence_tracks: 0` and suppressed same-frame duplicates, and exported Excel/ZIP counts match the deduplicated DB inventory.
