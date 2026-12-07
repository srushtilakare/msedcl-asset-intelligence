# MSEDCL Asset Intelligence — Physical Asset Accuracy, False-Positive Suppression, Multi-View Association & Deduplication Report

**Target Survey:** `test_last06` (`9f1af9e3-7467-4412-a91e-d991f2ec2e1f`)  
**Substation / Feeder / Workspace:** MIDC Substation / Chandan Jeera / `HT`  
**Scope:** Real-survey artifact audit, false-positive suppression, tracking fragmentation reduction, conflict-safe multi-view association, manual verification & export safeguards, hard-negative mining preparation, and cached-artifact experimental replay (without rerunning full RT-DETR inference, modifying model checkpoints, altering the 115-column unified Excel schema, or mutating existing `data/msedcl.db` records).

---

## Section A — Executive Summary & Safety Guarantees

Audit of `test_last06` confirmed why 61 persisted physical asset candidates exhibited false positives (trees, bushes, parked truck, signboard/solar panel), severe tracking fragmentation, and duplicate multi-view candidates:

1. **Same-Frame Nested/Duplicate RT-DETR Boxes (`iou_threshold=None`)**: 30 nested or heavily overlapping same-frame boxes (such as `f300`, `f735`, `f1184`, `f1334`) previously survived directly into tracking, creating redundant tracks and permanent `simultaneous_observation_conflict` blocks.
2. **Temporal Tracking Fragmentation**: In the original baseline run, `33` of `65` tracks (`50.77%`) had only 1 observation because 1-hit tracks lacked velocity state for camera shift estimation and `0.5s` vertical pan displacements (`+302 px` to `+387 px`) exceeded the strict baseline gates (`local_dist_ratio <= 2.4`, `spatial_min_score >= 0.45`).
3. **Configuration & Profile Mismatch**: `tracklet_association_enabled` and `asset_grouping_auto_merge_enabled` were `False` in the `test_last06` job config, and frontend processing presets (`Balanced`, `Accuracy Priority`) did not populate backend tracking/verification flags.
4. **Closed-Set 4-Class Classifier Forced Choice**: The ConvNeXt classifier predicts only across 4 pole classes (`11kv_pole`, `33kv_pole`, `lt_pole`, `dtc`), so non-pole false detections (trees, foliage, horizontal vehicles, signboards) still receive plausible pole class names and sometimes high closed-set confidence.

### Non-Destructive Safety Guarantees Preserved
- **Existing SQLite Database Untouched**: `data/msedcl.db` (`61` persisted assets for `test_last06`) was not modified; all `287` original RT-DETR detections in `detections/` remain intact.
- **No Unreviewed Auto-Deletion**: Low-confidence or suspected false-positive detections are flagged (`suspected_false_positive`, `insufficient_observation_evidence`, `requires_pole_verification`) and excluded from default exports only as safeguards — never silently erased from raw detections or the database.
- **115-Column Excel Schema Preserved**: `final_export_packager.py` retains the 115-column unified export schema (`include_suspected_false_positives=False` acts as a row-level eligibility guard).
- **Honest Evaluation**: No manual ground-truth file was supplied during this session (`ground_truth_evaluated: false`); therefore, precision, recall, and false-positive rates are **not** fabricated (`evaluation_status: "not_evaluated_missing_manual_ground_truth"` in `accuracy_evaluation_report.json`).

---

## Section B — Visual & Persisted Artifact Audit Findings (`test_last06`)

Direct inspection of `processing_report.json`, `detection_coverage_report.json`, `tracking_quality_report.json`, `tracklet_association_report.json`, `session_001_detections.jsonl`, `session_001_tracks.json`, `asset_contact_sheet.html`, and generated contact sheets (`contact_sheet_01.png`–`06.png`) established:

- **Effective Baseline Configuration**: Model `rtdetr_x_fresh_1280_v8.4.80`, `2.0 FPS` (`132` sampled frames across `DJI_0844_W.MP4`, `DJI_0849_W.MP4`, `DJI_0854_W.MP4`, `DJI_0859_W.MP4`, `DJI_0864_W.MP4`), `imgsz=1280`, `conf=0.25`, `adaptive_recovery=False`, `secondary_inference=False`, `tracklet_association_enabled=False`, `asset_grouping_auto_merge_enabled=False`, `1744.35s` total runtime (`1519.62s` forward inference).
- **Detection Statistics**: `287` raw detections across `126/132` sampled frames (`<0.25: 0`, `0.25–0.40: 63`, `0.40–0.60: 52`, `0.60–0.80: 35`, `>=0.80: 137`).
- **Confirmed Visual Non-Pole False Positives**:
  - `POLE-0012` (tree/foliage, `det=0.425`, forced `lt_pole=0.541`)
  - `POLE-0030` (parked truck, `det=0.316`, wide aspect ratio `w/h=2.12`, `11kv_pole=0.434`)
  - `POLE-0035` (bush/vegetation, `det=0.359`, `11kv_pole=0.473`)
  - `POLE-0039`, `POLE-0040`, `POLE-0041` (tilted solar panel / signboard across 3 duplicate frames)
  - Vegetated low-confidence clutter candidates such as `POLE-0007` (`det=0.309`) and `POLE-0013` (`det=0.370`).
- **Confirmed Multi-View / Fragmentation Duplicates**:
  - `POLE-0002` + `POLE-0003`: Same physical pole fragmented across initial frames, cleanly merged into single candidate `POLE-0002` (`11kv_pole`, `0.8351`, `obs=2`) under Experiment F.

---

## Section C — Implemented Accuracy & Deduplication Architecture

### 1. Visual Audit & Ground-Truth Template (`backend/app/engines/tracking/visual_audit.py`)
- Generates survey-local `reports/asset_accuracy_audit.csv`, `reports/ground_truth_review_template.csv` (with strictly blank human ground-truth columns), and interactive `reports/asset_contact_sheet.html` with full-pole crops, frame metadata, and suspicion flags.

### 2. Same-Frame Duplicate Suppression & Candidate Verification (`backend/app/engines/tracking/candidate_verifier.py`)
- **`suppress_same_frame_duplicate_detections`**: Suppresses redundant nested/overlapping same-frame boxes (`iou_threshold=0.50`, `containment_threshold=0.72`, `min_containment_iou=0.20`), eliminating `30` duplicate detections on `test_last06` while protecting smaller distinct poles sitting near wide gantry/multi-pole boxes (`iou < 0.20`).
- **`verify_physical_pole_candidate`**: Scores non-interpolated observation count, track duration, peak/all detection confidence, horizontal non-pole geometry (`w/h`), crop green/vertical-edge cues, and closed-set classification entropy/top-2 margin into explicit statuses:
  - `supported_pole_candidate`
  - `requires_pole_verification`
  - `suspected_false_positive`
  - `insufficient_observation_evidence`
  - `manually_confirmed_pole` / `manually_rejected_non_pole`

### 3. Temporal Tracker Improvements (`backend/app/engines/tracking/tracker.py`)
- Added opt-in experimental profile controls: `local_dist_ratio_limit`, `spatial_min_score`, `min_scale_similarity`, `enable_camera_motion_compensation` (using 1-hit nearest geometry pairs + shift memory so vertical overhead pan frames do not reset velocity), and `suppress_same_frame_duplicates`.
- Preserves competing-candidate margin warnings (`competing detection candidate`, `detection competed with track_id=...`) in track metadata for manual verification.

### 4. Tracklet & Conflict-Safe Asset Grouping (`tracklet_associator.py`, `asset_associator.py`)
- Combined HSV + Sobel vertical/horizontal edge-orientation descriptor in `tracklet_associator.py` and grouped correlated `temporal_compatibility` + `recording_continuity` as one independent factor.
- Added vertical-pan horizontal-aligned spatial gate (`0.36` when `horiz_shift_norm <= 0.08` and `eff_gap_ms <= 2000`).
- Added vertical-pan fallback criteria and explicit `merge_decision` labels in `asset_associator.py`, plus resolved a confirmed-track absorption status bug.
- Preserved strict same-frame conflict protection (`conflict_pairs_protected: 135` in `test_last06` Experiment F) so co-visible poles in the same frame are never wrongly merged.

### 5. Manual Verification & Export Safeguards (`schemas/pipeline.py`, `repositories/pipeline_repository.py`, `api/pipeline.py`, `final_export_packager.py`)
- Added manual review decisions: `confirm_pole`, `reject_non_pole`, `confirm_duplicate`, `mark_distinct_poles` (with `duplicate_of_asset_code` and `false_positive_category`).
- Added export safeguard `include_suspected_false_positives=False` in `final_export_packager.py` so rejected poles, superseded duplicates, and unresolved `suspected_false_positive` records are withheld from approved customer deliverables while preserving the 115-column unified Excel format.

### 6. Profile Alignment (`config.py`, `pipeline_orchestrator.py`, `ProcessingConfigPanel.tsx`, `frontend/types/index.ts`)
- Added `accuracy_profile` (`baseline | balanced | experimental_accuracy_improvement`) and explicit UI profile presets + toggles so frontend selections map deterministically to backend tracking, tracklet, auto-merge, and candidate verification parameters.

---

## Section D — Cached-Artifact Experimental Replay Results (`test_last06`)

Executed non-destructively via `.venv\Scripts\python.exe scripts\replay_asset_association.py --survey-id 9f1af9e3-7467-4412-a91e-d991f2ec2e1f --experiment all` across `287` cached detections:

| Experiment | Raw Dets | Suppressed Same-Frame Dups | Tracks (`1-Hit`) | Single-Obs Ratio | Proposed Asset Groups | Suspected FP / Insufficient Obs | Valid Coords |
|---|---:|---:|---:|---:|---:|---:|---:|
| `A_baseline` (effective config) | 287 | 0 | 65 (`33`) | `0.5077` | 58 | 0 / 0 | 58 |
| `B_improved_tracking` | 287 | 30 | 37 (`9`) | `0.2432` | 35 | 0 / 0 | 35 |
| `C_tracklet_association` | 287 | 30 | 37 (`9`) | `0.2432` | 37 | 0 / 0 | 37 |
| `D_conflict_safe_grouping` | 287 | 30 | 37 (`9`) | `0.2432` | 37 | 0 / 0 | 37 |
| `E_candidate_verification` | 287 | 0 | 65 (`33`) | `0.5077` | 58 | 8 / — | 58 |
| **`F_combined` (all improvements)** | **287** | **30** | **37 (`9`)** | **`0.2432`** | **37** | **4 / 5** | **37** |

### Breakdown of `F_combined` Candidate Verification (`37` Proposed Groups)
From `candidate_verification_report.json`:
- `supported_pole_candidate`: **17**
- `requires_pole_verification`: **11**
- `insufficient_observation_evidence`: **5** (`POLE-0017` [orig `POLE-0006`], `POLE-0026` [`POLE-0047`], `POLE-0027` [`POLE-0048`], `POLE-0030` [`POLE-0053`], `POLE-0037` [`POLE-0061`])
- `suspected_false_positive`: **4**:
  - `POLE-0005` (orig `POLE-0007`): `suspicion_score=0.74`, `det=0.3086`, `possible_vegetation_or_foliage_heuristic`
  - `POLE-0008` (orig `POLE-0013`): `suspicion_score=0.68`, `det=0.3695`, `possible_vegetation_or_foliage_heuristic`
  - `POLE-0019` (orig `POLE-0030` parked truck): `suspicion_score=0.82`, `det=0.4651`, `w/h=2.12`, `cls_conf=0.4336`, `possible_vehicle_or_horizontal_structure_heuristic`
  - `POLE-0021` (orig `POLE-0035` bush/foliage): `suspicion_score=1.0`, `det=0.3590`, `cls_conf=0.4726`, `possible_vegetation_or_foliage_heuristic`

### Detection Confidence Sweep (`confidence_threshold_sweep.json`, `0.25..0.75`)
Raising the raw detector floor alone reduces baseline noise (`287 / 243 / 211 / 188 / 165 / 146` retained detections -> `58 / 48 / 38 / 34 / 31 / 26` baseline assets), but cannot safely replace temporal/geometry verification because genuine pole observations at oblique angles or distant views also occur in the `0.30–0.45` range.

---

## Section E — Hard-Negative Mining Preparation (`experiments/hard_negative_mining/`)

Executed `.venv\Scripts\python.exe scripts\prepare_hard_negative_dataset.py --survey-id 9f1af9e3-7467-4412-a91e-d991f2ec2e1f --audit-csv data\processed\9f1af9e3-7467-4412-a91e-d991f2ec2e1f\reports\asset_accuracy_audit.csv --fp-jsonl data\processed\9f1af9e3-7467-4412-a91e-d991f2ec2e1f\reports\replay_experiments\false_positive_candidates.jsonl`:
- `candidate_negatives`: **9** (exact 9 flagged assets from `false_positive_candidates.jsonl`)
- `confirmed_negatives`: **0** (enforces strict human-review gate before training ingestion)
- `confirmed_positives`: **0**
- `frames_preserved`: **9**
- Generated manifest: `experiments/hard_negative_mining/manifests/hard_negative_mining_manifest.csv`

---

## Section F — Generated Replay & Audit Artifacts (`test_last06`)

All generated artifacts are stored read-only under `data/processed/9f1af9e3-7467-4412-a91e-d991f2ec2e1f/reports/`:
- `asset_accuracy_audit.csv`
- `ground_truth_review_template.csv`
- `asset_contact_sheet.html`
- `replay_experiments/configuration_comparison.csv`
- `replay_experiments/before_after_asset_comparison.csv`
- `replay_experiments/before_after_comparison.html`
- `replay_experiments/physical_association_comparison.json`
- `replay_experiments/proposed_asset_groups.json`
- `replay_experiments/confidence_threshold_sweep.json`
- `replay_experiments/false_positive_candidates.jsonl`
- `replay_experiments/duplicate_candidate_pairs.jsonl`
- `replay_experiments/candidate_verification_report.json`
- `replay_experiments/tracking_fragmentation_report.json`
- `replay_experiments/accuracy_evaluation_report.json`

---

## Section G — Verification Results (Post-Final-Edit)

All automated checks were executed after all code edits:
- **Backend Unit & Integration Suite**: `.venv\Scripts\python.exe -m pytest tests\unit tests\integration -q` -> **136 passed in 98.15s** (`0` failed, `0` skipped).
- **Frontend TypeScript Check**: `frontend\node_modules\.bin\tsc.cmd -p frontend\tsconfig.json --noEmit` -> **exit 0**.
- **Frontend ESLint**: `cd frontend ; .\node_modules\.bin\eslint.cmd .` -> **0 errors** (10 pre-existing `@next/next/no-img-element` warnings).
- **Frontend Unit Tests**: `cd frontend ; node --test tests\frontend.test.mjs` -> **4 passed, 0 failed, 0 skipped**.
- **Survey Replay Verification**: `scripts\replay_asset_association.py --survey-id 9f1af9e3-7467-4412-a91e-d991f2ec2e1f --experiment all` + `scripts\prepare_hard_negative_dataset.py` -> **exit 0**.

---

## Section H — Known Limitations & Remaining Ambiguity

1. **Manual Ground Truth Pending**: Without annotated ground truth in `ground_truth_review_template.csv`, true-positive recall and false-positive suppression precision cannot be claimed quantitatively (`accuracy_evaluation_report.json` reflects this gap honestly).
2. **Heuristic Limits Without Detector Retraining**:
   - In Experiment `F_combined`, proposed asset `POLE-0007` (`POLE-0010; POLE-0012; POLE-0014; POLE-0015; POLE-0017`, `cls_conf=0.5959`) experienced frame `315`/`450`/`465` competition where tree candidate `POLE-0012` (`det=0.425`) competed with `track_id=7` (`score_diff=0.031`). The system preserved competing-candidate warnings and flagged `requires_pole_verification` so an engineer inspects it rather than trusting a silent merge.
   - Proposed asset `POLE-0022` absorbed `POLE-0036; POLE-0038; POLE-0039; POLE-0041`, where the tilted solar panel (`POLE-0039`) sat in horizontal proximity across `1169->1184->1199`, receiving `requires_pole_verification` (`cls_conf=0.6435`).
   - Heuristic geometry and vegetation color checks cannot substitute for hard-negative retraining of RT-DETR and adding an explicit `non_pole` / background head to the classifier.
3. **Co-Visible Close Poles & Drone GPS Resolution**: Multi-pole scenes (`2–6` poles per frame) inherently share or closely space camera GPS coordinates (`0.00m–2.94m` conflicts); visual verification and `confirm_duplicate` vs `mark_distinct_poles` actions remain essential.

---

## Section I — Next Operational Workflow (User Checklist)

1. **Inspect Visual Comparisons (No DB Changes)**:
   - Open `data/processed/9f1af9e3-7467-4412-a91e-d991f2ec2e1f/reports/asset_contact_sheet.html` and `data/processed/9f1af9e3-7467-4412-a91e-d991f2ec2e1f/reports/replay_experiments/before_after_comparison.html` in a browser.
2. **Complete Manual Ground Truth & Run Quantitative Eval (Optional)**:
   - Fill manual labels in `ground_truth_review_template.csv` and re-run:
     ```powershell
     .venv\Scripts\python.exe scripts\replay_asset_association.py --survey-id 9f1af9e3-7467-4412-a91e-d991f2ec2e1f --experiment all --gt-file <path-to-filled-gt-csv>
     ```
3. **Confirm Hard Negatives for Future Retraining**:
   - Move/review verified false positives in `experiments/hard_negative_mining/manifests/hard_negative_mining_manifest.csv` (`confirmed_negatives`) before retraining RT-DETR or adding a `non_pole` classifier class.
4. **Test New Profile Safely on Future Surveys or Exports**:
   - Select **`Experimental Accuracy Improvement`** (`accuracy_profile="experimental_accuracy_improvement"`) in `ProcessingConfigPanel` when running a fresh survey or test copy.
   - Review flagged candidates using the manual verification endpoint actions (`confirm_pole`, `reject_non_pole`, `confirm_duplicate`, `mark_distinct_poles`) before triggering final export with `include_suspected_false_positives=false` (default safeguard).
