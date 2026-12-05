# Phase 4B — Fragmented Track Recovery and Cross-Clip Pole Association

> **Date:** 2026-12-06  
> **Previous Phases:** Phase 4A (`docs/final_development/phase_04a_temporal_tracking.md`)  
> **Scope:** Within-clip fragmented tracklet recovery, validated consecutive cross-clip pole association (supporting bidirectional full-view and top-view retention), multi-factor conservative scoring without single-factor shortcuts, hard identity conflict & anti-transitivity safeguards, and `tracklet_association_report.json` diagnostics.

---

## 1. Existing Association Implementation Reviewed

- **`backend/app/engines/tracking/asset_associator.py`**: `associate_physical_assets()` directly grouped confirmed `PoleTrack`s into `PhysicalPoleAsset` objects via a greedy single-pass loop (`for track in candidate_tracks: for grp in groups:`).
- **`backend/app/engines/tracking/tracker.py` & `view_selector.py`**: Within-clip `ByteTrackStyleTracker` (strictly `same_clip_only=True`) and `select_best_top_view()` / `select_best_classification_view()` downstream view selectors.
- **`backend/app/engines/video/session_validator.py` & `backend/app/engines/telemetry/master_srt.py`**: Recording session boundaries and `recording_gap_from_previous_clip_ms` provenance in `clip_offsets`.

---

## 2. Actual Problems Identified

1. **Master playback continuity treated as real recording continuity**: Across clips, `asset_associator.py` computed `gap_ms = track.start_timestamp_ms - last_track.end_timestamp_ms`, allowing concatenated clips separated by multi-minute recording breaks to merge whenever `center_dist <= 0.15`.
2. **Missing GPS treated as compatible & single-factor merging**: `geo_compatible = geo_dist_m is None or geo_dist_m <= spatial_limit_m` allowed sparse-evidence merges and single-metric matching without requiring multi-factor agreement.
3. **Greedy sequential chaining lacked ambiguity and anti-transitivity checks**: No dedicated tracklet candidate inspection, no ambiguity margin when multiple tracklets competed, and no transitive-cycle check preventing chains from linking two conflicting tracks.
4. **No full-view / top-view transition flexibility**: Rigid aspect-ratio checks risked rejecting valid cross-clip matches when a drone transitioned from oblique full-view to nadir top-view (or vice versa), while no `tracklet_association_report.json` existed.

---

## 3. Changes Implemented

1. **Opt-In Configuration (`backend/app/core/config.py`, `backend/app/schemas/pipeline.py`, `backend/app/api/pipeline.py`)**:
   - Added `tracklet_association_enabled=False` (opt-in default preserving existing behavior cleanly), `tracklet_cross_clip_enabled`, `tracklet_within_clip_max_gap_seconds`, `tracklet_cross_clip_max_gap_seconds`, `tracklet_min_evidence_factors`, `tracklet_auto_accept_threshold`, `tracklet_ambiguity_margin`, and `tracklet_use_appearance_descriptor`.
2. **Tracklet & Association Engine (`backend/app/engines/tracking/tracklet_associator.py`)**:
   - Implemented `PoleTracklet`, `build_tracklets()`, `compute_lightweight_appearance_descriptor()`, `appearance_cosine_similarity()`, `TrackletAssociationCandidate`, `generate_tracklet_candidates()`, `associate_tracklets()`, `build_tracklet_association_report()`, and `save_tracklet_association_artifacts()`.
3. **Minimal Compatibility Integration (`backend/app/engines/tracking/asset_associator.py`, `backend/app/services/pipeline_orchestrator.py`)**:
   - Updated `_tracks_overlap_in_frame()` in `asset_associator.py` to enforce session isolation (`session_id` mismatch guard) and accepted `tracklet_association_result` so validated tracklet chains preserve full-view and top-view observations together without overriding hard conflicts.
   - Integrated per-session `associate_tracklets()` inside `asset_association_and_views` before `associate_physical_assets()`, passing clip recording gaps from `merge_reports` and persisting `tracks/tracklet_association_report.json` and `tracks/tracklet_candidates.jsonl`.

---

## 4. Tracklet Representation

- **`PoleTracklet`** preserves `tracklet_id` (original `track_id`), `session_id`, `source_clip_index`, `source_clip_indices`, `source_video`, master playback timestamps (`start_timestamp_ms`, `end_timestamp_ms`), original recording timestamps (`start_recording_timestamp`, `end_recording_timestamp`), `start_global_frame`/`end_global_frame`, `start_source_frame`/`end_source_frame`, `observation_count`, `bounding_box_history`, `first_reliable_bbox`/`last_reliable_bbox`, `estimated_motion_px_per_s`, `confidence_stats`, `lifecycle_state`, `representative_crop_paths`, `telemetry_summary`, `start_view_profile`/`end_view_profile`, `frame_keys` `(clip_index, source_frame_index)`, and the original `PoleTrack` reference untouched.

---

## 5. Within-Clip Fragmented Track Recovery & Cross-Clip Logic

- **Bounded candidate windows (`generate_tracklet_candidates`)**: Scans forward only across tracks belonging to the same `session_id`, same or immediately consecutive clip (`clip_diff in {0, 1}`), and playback lookahead within `max(within_clip_max_gap_ms, cross_clip_max_gap_ms)`, avoiding exhaustive unrelated pairs.
- **Within-clip fragments**: Recovers tracks split across temporary occlusions, missed detections, or sparse sampling gaps while respecting simultaneous `(clip_index, source_frame_index)` / `global_frame_index` conflicts.
- **Cross-clip continuity**: Handles `source_frame_index` reset to `0` at clip boundaries cleanly; inspects original SRT recording timestamp gaps (`original_recording_timestamp`) and `recording_gap_from_previous_clip_ms` from session merge reports rather than relying on concatenated playback timestamps alone. Tracks across non-consecutive clips, unrelated sessions, or large/inverted recording gaps (`> cross_clip_max_gap_seconds` or `< -2s`) fail with `recording_continuity_failure`.

---

## 6. Association Evidence, Scoring & Viewpoint Handling

Each candidate evaluates up to 7 factors without ever substituting missing evidence with positive credit:
1. `temporal_compatibility` (`w=0.20`): Elapsed gap relative to within-clip or cross-clip limit.
2. `recording_continuity` (`w=0.15`): Original recording timestamp / verified clip continuity (`missing` if cross-clip continuity unverified).
3. `motion_and_spatial_continuity` (`w=0.30`): Forward-extrapolated tail bbox overlap/center distance vs diagonal; requires `>= 0.35`.
4. `geometry_and_viewpoint` (`w=0.15` consistent / `0.20` cross-view): Box size compatibility for consistent views, or horizontal alignment & width compatibility across bidirectional **`full_to_top`** and **`top_to_full`** transitions so oblique-to-nadir view shifts are supported in either order.
5. `gps_supporting` (`w=0.10`): Haversine proximity only when valid GPS exists on both tracklets (`> spatial_limit_meters` triggers `gps_spatial_conflict`).
6. `appearance_similarity` (`w=0.10` / `0.05` cross-view): Normalized HSV 16x8 crop histogram cosine similarity when crops exist and `tracklet_use_appearance_descriptor=True` (down-weighted during `full_to_top`/`top_to_full` transitions to avoid background sky vs asphalt bias).
7. `confidence_quality` (`w=0.05`): Supporting minimum track mean confidence.

- Total score multiplies weighted accuracy by evidence completeness so sparse missing evidence conservatively produces `insufficient_evidence` or `ambiguous` (`< auto_accept_threshold`) instead of false `accepted`.

---

## 7. Hard Identity Conflict Protection & Decision Guards

- **Hard conflicts (`decision="rejected"`)**:
  - `unrelated_recording_session`
  - `simultaneous_observation_conflict`
  - `cross_clip_disabled` / `non_consecutive_clip_order`
  - `recording_continuity_failure`
  - `gps_spatial_conflict`
  - `temporally_inverted_within_clip` / `temporal_gap_exceeded`
- **Single-factor anti-cheat guards**: Blocks matching when GPS proximity alone or appearance similarity alone is high while spatial/motion continuity is weak (`< 0.35`), ignores predicted electrical class similarity, and requires `positive_factors >= tracklet_min_evidence_factors`.
- **Anti-transitivity & 1-to-1 chaining**: Deterministic descending-score resolution enforces `<= 1` incoming and `<= 1` outgoing link per tracklet, rejects any link that would merge components containing mutual hard-conflict tracklets (`transitive_conflict_with_existing_member`), and marks ties within `tracklet_ambiguity_margin` as `"ambiguous"` for review.

---

## 8. Configuration & Experimental Defaults

| Setting | Default | Purpose / Experimental Caveat |
|---|---|---|
| `tracklet_association_enabled` | `False` | Opt-in until validated on annotated multi-clip field footage |
| `tracklet_cross_clip_enabled` | `True` | Enables consecutive cross-clip checks when enabled |
| `tracklet_within_clip_max_gap_seconds` | `5.0` | Experimental starting window for within-clip occlusions/misses |
| `tracklet_cross_clip_max_gap_seconds` | `8.0` | Experimental starting ceiling for real recording gaps across consecutive clips |
| `tracklet_min_evidence_factors` | `2` | Prevents single-factor automatic links |
| `tracklet_auto_accept_threshold` | `0.65` | Experimental conservative score required for automatic acceptance |
| `tracklet_ambiguity_margin` | `0.10` | Margin flagging competing candidates as `ambiguous` |
| `tracklet_use_appearance_descriptor` | `True` | Lightweight HSV histogram supporting signal (not primary) |

---

## 9. Files Modified

- `backend/app/core/config.py`
- `backend/app/schemas/pipeline.py`
- `backend/app/api/pipeline.py`
- `backend/app/engines/tracking/tracklet_associator.py` (added)
- `backend/app/engines/tracking/asset_associator.py`
- `backend/app/services/pipeline_orchestrator.py`
- `tests/unit/test_phase4b_tracklet_association.py` (added)
- `docs/final_development/phase_04b_tracklet_association.md` (added)
- `docs/final_development/requirements_gap_analysis.md` (updated)

---

## 10. Tests Executed and Actual Results

1. **Phase 4B, 4A, CV, Phase 3C/3B/3A, and Model Unit Tests**:
   ```
   .venv\Scripts\python.exe -m pytest tests\unit\test_phase4b_tracklet_association.py tests\unit\test_phase4a_temporal_tracking.py tests\unit\test_cv_and_geolocation.py tests\unit\test_phase3c_selective_tiled_inference.py tests\unit\test_phase3b_adaptive_sampling.py tests\unit\test_phase3a_detection_baseline.py tests\unit\test_models_and_exports.py -v
   ```
   - **Result:** `34 passed in 37.58s` (`5/5` Phase 4B, `5/5` Phase 4A, `7/7` CV/geolocation, `6/6` Phase 3C, `4/4` Phase 3B, `4/4` Phase 3A, `3/3` models/exports).
   - Covered disabled defaults, within-clip occlusion recovery, cross-clip `full->top` and `top->full` retention of both views in one `PhysicalPoleAsset`, identical-GPS rejection, identical-appearance rejection, simultaneous-frame conflict, playback continuity with 120s real recording gap rejection, unrelated recording sessions, missing telemetry/appearance, ambiguity margin handling, anti-transitivity across conflicting components, determinism, preserved provenance, and end-to-end FFmpeg/orchestrator `tracklet_association_report.json` + `tracklet_candidates.jsonl` generation.

2. **API & Pipeline Integration Regression Tests**:
   ```
   .venv\Scripts\python.exe -m pytest tests\integration\test_pipeline_and_api.py tests\integration\test_new_endpoints_and_security.py -v
   ```
   - **Result:** `6 passed, 1 warning in 41.39s` (`4/4` `test_pipeline_and_api.py`, `2/2` `test_new_endpoints_and_security.py`; `StarletteDeprecationWarning` on `httpx` in `starlette.testclient`).

---

## 11. Remaining Limitations & Real-World Validation Requirements

- **No real-world association precision/recall measurement yet**: `tracklet_association_report.json` explicitly sets `real_association_accuracy_measured: False`; ground-truth physical asset IDs across real multi-clip DJI surveys are required to calibrate `within_clip_max_gap_seconds`, `cross_clip_max_gap_seconds`, and `auto_accept_threshold`.
- **Full asset-level deduplication deferred**: Merging residual tracklets separated by longer orbit returns, yaw turns, or complex multi-pole scenes remains deferred to Phase 4C.

---

## 12. Readiness for Phase 4C

**Ready for Phase 4C (Physical Pole Deduplication and Asset Grouping Hardening).**  
Phase 4B establishes conservative, conflict-guarded within-clip and cross-clip tracklet linking, preserves raw track/observation provenance and conflict pairs, retains both full-view and top-view observations under the same asset group, and emits full diagnostic JSON/JSONL artifacts.
