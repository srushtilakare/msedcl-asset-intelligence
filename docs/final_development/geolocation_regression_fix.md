# Pole Geolocation Regression Fix Report

> **Target Survey**: `test_last06` (`9f1af9e3-7467-4412-a91e-d991f2ec2e1f`) — MIDC Substation / Chandan Jeera / HT  
> **Reference Baseline Survey**: `last05` (`77feeaf7-7293-4bab-b84d-32c6f1353cfb`)  
> **Raw Input Folder**: `data/raw/Chandan Jira last06` (`DJI_0844_W`, `DJI_0849_W`, `DJI_0854_W`, `DJI_0859_W`, `DJI_0864_W`)  
> **Baseline Commit Inspected**: `26fa23d`

---

## 1. Root Cause Analysis (`test_last06` and `last05`)

Direct inspection of the raw DJI SRT files, `master_telemetry.jsonl`, `frame_mapping.jsonl`, `top_view_selection_report.json`, `geolocation_selection_report.json`, asset `evidence.json` files, SQLite DB (`data/msedcl.db`), and prior survey `last05` identified three compounding root causes behind `0 / 61` valid coordinates in `test_last06` (and `0 / 26` in `last05`):

1. **Primary Data/Parser Root Cause (`srt_parser.py`) — Unrecognized DJI `[longtitude: ...]` Spelling & `[Drone: Yaw:..., Pitch:..., Roll:...]` Format**:
   - All five DJI SRT files in `data/raw/Chandan Jira last06` contain valid paired latitude and longitude in every single subtitle block (`1,973` SRT entries total), written as:
     ```
     [Drone: Yaw:-62.4, Pitch:1.9, Roll:3.8] ... [latitude: 19.856395] [longtitude: 75.846879] [rel_alt: 17.820 abs_alt: 478.438]
     ```
   - `backend/app/engines/telemetry/srt_parser.py` only looked up keys `longitude`, `lon`, and `lng`. Every `"longtitude"` value fell through into `extra_telemetry`, setting `longitude = None` and `coordinate_valid = False` across all `1,973` telemetry entries.
   - As a direct consequence, `master_telemetry.jsonl` stored `latitude=19.856395, longitude=null, coordinate_valid=false`, and `frame_mapping.jsonl` marked all `1,978` video frames as `telemetry_match_status="missing_coordinates"` (`matched_frames=0`, `missing_coordinate_frames=1978`).
   - Additionally, `[Drone: Yaw:-62.4, Pitch:1.9, Roll:3.8]` caused `KEY_VAL_PATTERN` to store `drone="Yaw:-62.4"` instead of `drone_yaw="-62.4"`, losing drone yaw into `extra_telemetry`.
   - Prior survey `last05` (`77feeaf7-7293-4bab-b84d-32c6f1353cfb`) suffered from the same raw SRT spelling against those clips, producing `0 / 26` valid coordinates in SQLite.

2. **Phase 5B Top-View Eligibility & Non-Overhead Handling (`top_view_selector.py`)**:
   - All `287` candidate observations across the `61` assets in `test_last06` lacked camera gimbal metadata (`camera_orientation_available = false`), though `47` candidates were visually compact overhead candidates (`likely_overhead`).
   - Because `coordinate_valid` was `False`, Phase 5B flagged `invalid_gps_coordinates` on every candidate (`telemetry = 0.0`).
   - Even with valid GPS restored, **35 of 61 assets** in `test_last06` had non-GPS hard rejections on their best observation (`full_or_side_view_unsuitable`: 169 candidates / 18 selected fallbacks, `oblique_view_unsuitable`: 71 candidates / 15 selected fallbacks, `severe_boundary_truncation`: 45 candidates, `poor_frame_alignment`: 10 candidates), leaving them marked `is_valid_top_view = False` (`is_fallback = True`, score capped `< 0.45`).

3. **Phase 5C Geolocation Coordinate Withholding (`pole_geolocation.py`)**:
   - Lines `819–855` of `backend/app/engines/geolocation/pole_geolocation.py` discarded `primary["representative_lat"]` and `primary["representative_lon"]` and forced `latitude = None, longitude = None, coordinate_status = "unavailable", coordinate_evidence_status = "missing_top_view"` whenever `not valid_top` or `vp_level in {"full_or_side_view", "unknown_viewpoint"}`.
   - Had only `longtitude` been fixed without removing this hard withholding rule, `35 / 61` (`57.4%`) of the assets in `test_last06` would still have returned `Unavailable` coordinates despite having synchronized DJI drone GPS telemetry.

---

## 2. Previous Working Behavior vs Phase 5B/5C Restrictions

| Pipeline Stage | Previous Behavior (`Phase 3/5`) | Phase 5B/5C Regression State | Restored / Strengthened Behavior |
|---|---|---|---|
| **SRT Parsing** | Parsed `[latitude: ...]` and `[longitude: ...]` / `lon` / `lng` | Ignored DJI `[longtitude: ...]` typo & mangled `[Drone: Yaw:...]` | Accepts `longitude`, `longtitude`, `long`, `lon`, `lng` (and `lattitude`), and parses `[Drone\|Gimbal: Yaw:..., Pitch:..., Roll:...]` into normalized keys |
| **Top-View Selection** | Visual geometry heuristic picked best compact crop; never withheld geolocation | Missing gimbal metadata prevented `orientation_supported_overhead` (by design), while `oblique`/`full_or_side_view`/boundary-clipped crops set `is_valid_top_view=False` and caused Phase 5C to drop coords | Preserves honest Phase 5B grading (`likely_overhead` valid without gimbal metadata; oblique/side fallbacks honestly flagged `is_valid_top_view=False`, `is_fallback=True`, `requires_review=True`) without blocking coordinate extraction |
| **Neighboring GPS Extraction & Selection** | Anchor-centered `±6` window with paired dominant/cluster coordinate | Computed `representative_lat`/`lon`, then returned `(None, None)` whenever `not valid_top` | Never discards valid paired coordinates; separates coordinate **availability** from **reliability**; guards against picking distant modes across abrupt jumps; adds controlled Step F fallbacks (`alternate_asset_observation_window`, bounded `[5, 15, 30, 60]` windows with jump/span guard, `direct_entry_fallback`) |
| **Classification Full-Pole Image** | Preserved full-view image for classification & Excel export | Unchanged | Strictly preserved; `top_view` remains internal and never replaces `full_view.jpg` / `classification_view` |

---

## 3. Exact Pipeline Trace for Example Assets (`POLE-0001` through `POLE-0005`)

All 5 assets come from `DJI_0844_W.MP4` / `DJI_0844_W.SRT` in `test_last06`:

| Asset | Class (Conf) | Top-View Frame & Level | Valid Top View | Before (DB `26fa23d`) | After Recompute (Dry-Run) | Quality | Repeat Support | Coord Status / Evidence Status |
|---|---|---|---|---|---|---|---|---|
| **POLE-0001** | `33kv_pole` (`0.86`) | Frame `0`, `likely_overhead` | `True` | `Unavailable` (`0.0767`) | `19.85639500, 75.84687900` | `0.4941` | `7 / 7` (`0.0m` disp) | `requires_review` / `ambiguous_coordinate` |
| **POLE-0002** | `11kv_pole` (`0.87`) | Frame `0`, `likely_overhead` | `True` | `Unavailable` (`0.0818`) | `19.85639500, 75.84687900` | `0.4325` | `7 / 7` (`0.0m` disp) | `requires_review` / `ambiguous_coordinate` |
| **POLE-0003** | `11kv_pole` (`0.80`) | Frame `15`, `likely_overhead` | `True` | `Unavailable` (`0.0690`) | `19.85639500, 75.84687900` | `0.4115` | `13 / 13` (`0.0m` disp) | `requires_review` / `ambiguous_coordinate` |
| **POLE-0004** | `33kv_pole` (`0.91`) | Frame `15`, `likely_overhead` *(boundary truncated)* | `False` | `Unavailable` (`0.0698`) | `19.85639500, 75.84687900` | `0.2010` | `13 / 13` (`0.0m` disp) | `requires_review` / `ambiguous_coordinate` |
| **POLE-0005** | `11kv_pole` (`0.95`) | Frame `105`, `oblique_top_view` *(fallback)* | `False` | `Unavailable` (`0.0466`) | `19.85639800, 75.84687200` | `0.1742` | `3 / 13` (`0.237m` disp) | `requires_review` / `ambiguous_coordinate` |

*Note*: `POLE-0001`–`POLE-0004` are all visible together in the initial frames (`0` and `15`) over the substation gantry, so multi-pole frame co-occurrence and cross-asset proximity (`0.00m`–`0.80m`) correctly flag them `requires_review` / `ambiguous_coordinate` while preserving valid synchronized drone GPS coordinates. `POLE-0004` and `POLE-0005` also previously had `valid_top_view = False`; their coordinates are now retained rather than dropped.

---

## 4. Duplicate Verification Summary (`POLE-0002` and `POLE-0003`)

Direct visual inspection of `data/processed/9f1af9e3-7467-4412-a91e-d991f2ec2e1f/assets/POLE-0002/` (`classification_view.jpg`, `annotated_frame.jpg`) and `POLE-0003/` (`classification_view.jpg`, `annotated_frame.jpg`), plus their detection metadata:
- **`POLE-0002`** (track `2`): single observation at frame `0` (`00:00:00.000`, `DJI_0844_W.MP4`), bbox `[890.62, 468.18, 1070.69, 596.96]`, detection confidence `0.6822`, classified `11kv_pole` (`0.8684`).
- **`POLE-0003`** (track `3`): single observation at frame `15` (`00:00:00.500`, `DJI_0844_W.MP4`), bbox `[890.71, 791.29, 1073.40, 933.10]`, detection confidence `0.4700`, classified `11kv_pole` (`0.8017`).
- Both images depict the **exact same overhead brown H-frame crossarm with three vertical insulator strings and diagonal/white conductors**, shifted vertically downward (`dy ≈ +330 px` across `0.5s`, same `x ≈ 891..1073`) as the camera pitched/moved upward between frames `0` and `15`. Because `dy ≈ 330 px` eliminated bbox IoU overlap at the 15-frame stride and `tracklet_association_enabled = False`, ByteTrack created two separate single-frame tracks.
- **Preservation Decision**: Per strict identity safety rules, `POLE-0002` and `POLE-0003` are **NOT auto-merged**. Both distinct `PhysicalAsset` records are preserved, and geolocation reports flag their `identical_selected_coordinates` (`0.00m`) conflict (`requires_review`) for operator confirmation.

---

## 5. Summary of Codebase Changes

- **`backend/app/engines/telemetry/srt_parser.py`**:
  - Added `_pop_first_key` handling DJI `"longtitude"` (and `"long"`, `"lon"`, `"lng"`) and `"lattitude"` alongside `"latitude"`/`"lat"`.
  - Fixed `[Drone: Yaw:..., Pitch:..., Roll:...]` and `[Gimbal: ...]` nested prefix parsing so `drone_yaw`, `drone_pitch`, `drone_roll` (and `gimbal_*` when present) map cleanly into `camera_orientation`.
- **`backend/app/engines/geolocation/pole_geolocation.py`**:
  - Extended `_find_telemetry_index` with session-safe basename matching for `source_subtitle_index` + fallback matching by exact `recording_timestamp` and `source_frame_index`/`FrameCnt`.
  - Updated `_analyze_gps_window` so when the dominant repeated coordinate diverges from a valid anchor across an abrupt jump (`center_to_dom_dist_m > jump_thresh_m`), selection falls back to the anchor-consistent cluster/entry (`anchor_consistent_cluster` / `anchor_consistent_fallback`) while preserving ambiguity flags instead of blindly assigning a distant interval's coordinate.
  - Replaced the Phase 5C coordinate-withholding guard on `not valid_top` / `full_or_side_view` / `oblique_top_view` with honest fallback retention (`fallback_coordinate_estimate` + `coordinate_status="requires_review"` + `review_required=True` + quality penalty).
  - Implemented Step F controlled fallbacks (`alternate_asset_observation_window`, bounded `[5, 15, 30, 60]` windows guarded against `jump_threshold_meters` / excessive span, and `direct_entry_fallback`).
  - Distinguished genuine gimbal orientation from drone body attitude (`has_camera_orientation`) in `available_evidence` / `missing_evidence`.
- **`backend/app/engines/geolocation/geolocation_reports.py`**:
  - Updated `build_geolocation_selection_report` to check gimbal orientation keys (`assets_missing_camera_orientation`) accurately and report `assets_with_valid_coordinates`, `assets_with_unavailable_coordinates`, and `assets_with_fallback_coordinates`.
- **API, Exports & Frontend**:
  - `backend/app/api/pipeline.py`: Included `selected_telemetry_index`, `coordinate_status`, `coordinate_method`, and `gps_dispersion_meters` consistently in `/assets/{asset_id}/geolocation-context`.
  - `frontend/components/assets/AssetInventoryPanel.tsx`, `frontend/components/review/GeolocationReviewPanel.tsx`, `frontend/app/assets/[assetId]/page.tsx`: Display coordinates at 8 decimal places (or `Unavailable` when null), coordinate status badge, and matched SRT telemetry index cleanly.
  - `frontend/components/shared/StatusBadge.tsx`: Added badge styling for granular coordinate statuses (`supported_drone_coordinate_estimate`, `estimated_requires_review`, `fallback_coordinate_estimate`, `ambiguous_coordinate`, `missing_telemetry`, `invalid_coordinate`, `manually_verified`).
  - `backend/app/engines/export/unified_schema.py` and `gis_exporter.py`: Preserved unchanged 115-column schema (`8` decimal coordinates + `srt_derived_coordinate_pair_not_survey_dgps` provenance + full pole image); GeoJSON/KML/CSV/JSON cleanly include recovered `requires_review` / `fallback_coordinate_estimate` coordinates.
- **`scripts/recompute_geolocation.py`**:
  - Added geolocation-only recomputation CLI (`--dry-run` default, explicit `--apply` with timestamped SQLite backup under `data/backups/` and atomic DB transaction). Re-parses source SRTs, re-syncs frame mappings, re-runs Phase 5B/5C geolocation, preserves `verified` / human-reviewed assets and `classification_view` / classification predictions untouched.

---

## 6. Separation Between Coordinate Availability and Reliability

Valid synchronized drone coordinates are now **never** overwritten with `None` because of missing camera gimbal orientation, heuristic viewpoint fallback (`likely_overhead`, `oblique_top_view`, `full_or_side_view`), low coordinate quality score, low repetition ratio, multi-pole frame co-occurrence, or ambiguous asset identity:
- `coordinate_status` maintains DB/API/filter compatibility: `"estimated"`, `"requires_review"`, `"verified"`, `"unavailable"`.
- `coordinate_evidence_status` preserves granular reliability:
  - `supported_drone_coordinate_estimate` -> `"estimated"` (`review_required = False`)
  - `estimated_requires_review` -> `"requires_review"` (`review_required = True`)
  - `fallback_coordinate_estimate` -> `"requires_review"` (`review_required = True`, non-overhead fallback or Step F fallback / single-entry support)
  - `ambiguous_coordinate` -> `"requires_review"` (`review_required = True`, competing modes, abrupt jump, multi-pole co-occurrence, ambiguous sync, or cross-asset coordinate conflict)
  - `missing_telemetry` / `invalid_coordinate` -> `"unavailable"` (`latitude = None, longitude = None`) — used **only** when no valid synchronized GPS pair exists anywhere for the asset
  - `manually_verified` -> `"verified"` (never auto-assigned)

---

## 7. Dry-Run Recomputation Verification Results

### `test_last06` (`9f1af9e3-7467-4412-a91e-d991f2ec2e1f`)
- **Telemetry Sync**: `1,978 / 1,978` video frames matched with valid GPS (`missing_coordinate_frames = 0`, down from `1,978`).
- **Before**: `0 / 61` assets with valid coordinates (`unavailable: 61`).
- **After (Dry-Run)**: **`61 / 61` assets with valid coordinates** (`unavailable: 0`).
  - `coordinate_status`: `requires_review: 61`
  - `coordinate_evidence_status`: `ambiguous_coordinate: 58`, `fallback_coordinate_estimate: 2`, `estimated_requires_review: 1`
  - `top_view`: `eligible_top_view = 26`, `missing_top_view (fallback) = 35`, `assets_missing_camera_orientation = 61`
  - Repetition support: `min=3, median=4.0, mean=6.787, max=13` entries; Spatial dispersion: `min=0.0m, median=0.394m, mean=0.366m, max=0.948m`
  - Cross-asset conflicts detected: `117` pairs across `56` conflicting assets (including `POLE-0002` / `POLE-0003` preserved distinctly).

### Comparison with `last05` (`77feeaf7-7293-4bab-b84d-32c6f1353cfb`)
- **Before**: `0 / 26` valid coordinates (`unavailable: 26`, caused by the same `[longtitude: ...]` SRT key in `Chandan Jira last06`).
- **After (Dry-Run)**: **`26 / 26` valid coordinates** (`unavailable: 0`, `ambiguous_coordinate: 22`, `fallback_coordinate_estimate: 3`, `estimated_requires_review: 1`, `conflicts: 18`).

---

## 8. Exact Command for Applying Geolocation Recomputation

Dry-run first (safe inspection):
```powershell
.venv\Scripts\python.exe scripts\recompute_geolocation.py --survey-id 9f1af9e3-7467-4412-a91e-d991f2ec2e1f --dry-run
```

Apply recomputation (creates a timestamped SQLite backup in `data/backups/` before updating `data/msedcl.db` and `data/processed/9f1af9e3-7467-4412-a91e-d991f2ec2e1f/` in a single transaction, leaving `verified` coordinates and `classification_view` outputs untouched):
```powershell
.venv\Scripts\python.exe scripts\recompute_geolocation.py --survey-id 9f1af9e3-7467-4412-a91e-d991f2ec2e1f --apply
```

---

## 9. Exact Instructions for Regenerating Excel & GIS Exports

After running `--apply`, regenerate the unified 115-column Excel workbooks (`HT_pole_import.xlsx`, `LT_pole_import.xlsx`, `DTC_import.xlsx`, `HT_LT_composite_pole_import.xlsx`), GeoJSON/KML/CSV/JSON files, and ZIP deliverables from the updated SQLite database via the backend API (or Python repository call):

- **Via REST API** (with backend server running):
  ```powershell
  Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/api/v1/surveys/9f1af9e3-7467-4412-a91e-d991f2ec2e1f/exports/regenerate" -ContentType "application/json" -Body '{"export_policy":"draft_include_proposed"}'
  ```
- **Via Python CLI** (offline):
  ```powershell
  .venv\Scripts\python.exe -c "from backend.app.database.session import SessionLocal; from backend.app.repositories import pipeline_repository as repo; db=SessionLocal(); print(repo.regenerate_exports_from_db(db, '9f1af9e3-7467-4412-a91e-d991f2ec2e1f', export_policy='draft_include_proposed')); db.close()"
  ```

---

## 10. Remaining Review Flags & Honest Limitations

- All `61` recovered coordinates in `test_last06` remain marked `review_required = True` (`coordinate_status = "requires_review"`) because DJI SRT telemetry lacks camera gimbal metadata (`assets_missing_camera_orientation = 61`), dense substation/span scenes place multiple poles in the same video frame and within `< 3.0m` of neighboring assets (`117` pair conflicts across `56` assets), and `35` assets rely on non-overhead or boundary-truncated fallback observations.
- Drone SRT GPS records the aircraft position rather than surveyed physical pole-base DGPS coordinates (`srt_derived_coordinate_pair_not_survey_dgps`); ground verification or manual map review is still required before promoting any coordinate to `verified` (`manually_verified`).
- Duplicate track candidates such as `POLE-0002` and `POLE-0003` remain separate records awaiting operator confirmation in the UI/review workflow.
- Pole altitude and `location_code_x` / `location_code_y` remain blank (`unavailable_blank`) because drone AGL/MSL altitude must never be exported as pole height or surveyed ground elevation.
