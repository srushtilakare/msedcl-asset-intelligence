# Phase 4A — Tracking Audit and Reliable Temporal Pole Association

> **Date:** 2026-12-06  
> **Previous Phases:** Phase 3A/3B/3C (`docs/final_development/phase_03c_selective_tiled_inference.md`)  
> **Scope:** Within-clip timestamp-aware temporal tracking audit and hardening, multi-factor association with camera-pan compensation, high/low-confidence candidate handling, track lifecycle management, `tracking_quality_report.json` diagnostics, and deterministic JSONL replay.

---

## 1. Existing Tracking Architecture and Actual Behavior

- **Identity**: `ByteTrackStyleTracker` in `backend/app/engines/tracking/tracker.py` is a **custom ByteTrack-inspired two-stage Hungarian tracker** (not upstream Kalman-filter ByteTrack).
- **Previous behavior**:
  - Used an EMA corner-coordinate velocity vector normalized by integer frame gap `(frame_index - last_frame_index) / sample_interval`.
  - Scored pairs strictly using scalar `1.0 - IoU` gated by `iou_threshold` (`0.3`), running two sequential bipartite Hungarian assignments (Stage 1: `>= 0.45`; Stage 2: remaining unmatched tracks against `[0.15, 0.45)`).
  - Unmatched low-confidence detections were silently discarded instead of being retained as unconfirmed candidates.
  - Track creation/termination used only integer `age_since_update > max_age_frames` (`30` scaled by `sample_interval`), exposing no lifecycle transitions, elapsed durations, or tracking quality reports.

---

## 2. Problems Identified

1. **Frame-index-only timing failed on FPS, irregular, VFR, and adaptive sampling**: Treating `(frame_index - last_frame_index) / sample_interval` as elapsed time distorted motion prediction and track aging under fixed FPS sub-sampling (`sample_interval=1` on e.g. 2 FPS streams), adaptive recovery bursts (6–12 FPS), and VFR/failed-frame gaps.
2. **Pure IoU matching fragmented fast panning poles**: Slender electrical poles (15–40 px wide) shifting smoothly across consecutive frames under drone pan or sparse sampling frequently drop to `IoU == 0.0`, splitting a single physical pole into duplicate tracks.
3. **Unmatched low-confidence candidates discarded**: Valid but dim/distant candidates (`low_conf_threshold <= conf < high_conf_threshold`) that did not match an existing track were dropped cleanly rather than preserved for review, while upstream filtering couldn't separately preserve tracking candidates without lowering primary detection thresholds.
4. **Cross-clip & ambiguity blind spots**: No clip-boundary isolation inside the temporal tracker itself, no explicit per-observation association provenance or competition ambiguity logging, and no `tracking_quality_report.json` summary.

---

## 3. Changes Implemented

1. **Timestamp-Aware & Multi-Factor Temporal Tracker (`backend/app/engines/tracking/tracker.py`)**:
   - Upgraded `_ActiveTrack`, `_score_pair`, and `ByteTrackStyleTracker` to track elapsed presentation time `dt_ms` from `frame_timestamp_ms` / telemetry `global_pts_ms` / `det.timestamp_ms` (falling back explicitly to 30-FPS step estimation when timestamps are absent, counting `timestamp_fallback_frames`).
   - Added `(cx, cy, w, h)` pixels/ms EMA velocity prediction plus anchor-based global `camera_shift` estimation (`_estimate_camera_shift`) for newly created 1-hit tracks.
   - Replaced scalar IoU-only matching with conservative multi-factor compatibility (`best_iou`, normalized center displacement vs diagonal & local box scale, width/height `scale_sim`, and `aspect_sim`), enforcing `same_clip_only=True` inside Phase 4A.
2. **Lifecycle States, High/Low Confidence Rules & Provenance (`backend/app/engines/tracking/tracker.py`)**:
   - Extended `TrackObservation` (`session_id`, `association_method`, `association_score`, `elapsed_from_prev_ms`, `ambiguity_reasons`) and `PoleTrack` (`session_id`, `min_confidence`, `duration_ms`, `missed_observation_duration_ms`, `missed_intervals_count`, `recovered_count`, `lifecycle_state`, `lifecycle_history`, `terminated_by_timeout`, `ambiguous_association_reasons`, `candidate_review_status`, `requires_review`) while keeping full positional backward compatibility.
   - Retained unmatched low-confidence candidates as `requires_review` (`isolated_low_confidence`, `is_confirmed=False`) and single-frame detections (`single_observation`, `is_confirmed=False`) without silently promoting isolated low-confidence detections to confirmed poles.
3. **Tracking Quality Report & Orchestrator Wiring (`backend/app/services/pipeline_orchestrator.py`, `backend/app/core/config.py`, `backend/app/schemas/pipeline.py`, `backend/app/api/pipeline.py`)**:
   - Exposed `tracker_max_age_seconds`, `tracker_high_conf_threshold`, `tracker_low_conf_threshold`, `tracker_candidate_min_confidence`, `tracker_max_center_distance_ratio`, and `tracker_ambiguity_margin`.
   - Passed `frame_timestamp_ms` and tracking config across both single-pass and multi-pass chronological replay, updated `reconstruct_tracks_from_detections_jsonl()`, and emitted `tracks/tracking_quality_report.json`.

---

## 4. Association Strategy

- **Two-Stage 1-to-1 Hungarian Assignment**:
  - **Stage 1**: Matches all active tracks against reliable high-confidence detections (`conf >= tracker_high_conf_threshold`).
  - **Stage 2**: Matches remaining unmatched active tracks (including `temporarily_lost` tracks) against lower-confidence candidates (`cand_floor <= conf < tracker_high_conf_threshold`).
- **Dual Conservative Compatibility Paths (`_score_pair`)**:
  - **Path 1 (`iou_and_motion`)**: Direct overlap `best_iou >= iou_threshold` with minimum size compatibility (`scale_sim >= 0.25`).
  - **Path 2 (`spatial_motion_continuation`)**: Allows association under rapid camera pan or sparse sampling when `min_dist_norm <= max_center_distance_ratio` (`0.22`), `local_dist_ratio <= 2.4`, `scale_sim >= 0.45`, `aspect_sim >= 0.45`, and blended spatial-geometric score `>= 0.45` (capped at `0.84` so direct IoU matches dominate).
- **Ambiguity Recording**: If a competing track or candidate also passes gating within `ambiguity_margin` (`0.12`) without clear IoU dominance (`best_iou - alt_iou < 0.25`), the deterministic Hungarian winner is kept, the match is tagged with `ambiguity_reasons`, and the track is marked `requires_review=True` (`lifecycle_state="requires_review"`).

---

## 5. Timestamp-Aware Tracking Logic

- **Elapsed Time Resolution (`_resolve_frame_timestamp_ms`)**: Prefers explicit `frame_timestamp_ms`, then telemetry `global_pts_ms`, then detection `timestamp_ms`. If all are absent or invalid, computes fallback timestamps from frame index gap at 30 FPS and increments `timestamp_fallback_frames` in `tracking_quality_report.json`.
- **Expiration (`_effective_max_age_ms`)**: Computes `missed_duration_ms = current_ts_ms - track.last_timestamp_ms`. Tracks expire only when `missed_duration_ms > eff_max_age_ms` (where `eff_max_age_ms` adapts cleanly to sparse `sample_interval > 1` or irregular median frame intervals) or the safety frame-gap ceiling triggers.

---

## 6. Track Lifecycle Management

- **`tentative`**: Initial state for a newly detected high-confidence pole (`hit_count < min_hits`).
- **`confirmed`**: Reached once `hit_count >= min_hits` and supported by at least one reliable observation (`has_high_conf=True`) without unresolved ambiguity.
- **`temporarily_lost`**: Active track missed on one or more sampled frames (`missed_intervals_count += 1`) while still within `eff_max_age_ms`.
- **`recovered`**: Previously `temporarily_lost` track successfully re-associated (`recovered_count += 1`), preserving its identity across short interruptions before resuming `confirmed`.
- **`terminated`**: Recorded in `lifecycle_history` (`terminated_by_timeout=True`) when `missed_duration_ms` exceeds `eff_max_age_ms` (separate from clip-end flushing in `finalize_all()`).
- **`requires_review`**: Assigned when a track contains only isolated low-confidence observations (`isolated_low_confidence`), a single observation (`single_observation`), or recorded association ambiguity (`ambiguous_association_reasons`).

---

## 7. Nearby Pole Protection

- **Strict Per-Frame 1-to-1 Invariant**: Hungarian bipartite matching enforces at most one detection per track and one track per detection per frame; co-occurring detections in the same frame always keep distinct track IDs.
- **No Unjustified Merging**: Overlapping bounding boxes in the same frame, similar appearance, or shared drone GPS never trigger track merging. Competing overlap events are preserved as reviewable ambiguity diagnostics.
- **Within-Clip Scope (`same_clip_only=True`)**: Tracks never cross `source_clip_index` boundaries during Phase 4A; cross-clip physical asset consolidation remains deferred to Phase 4B.

---

## 8. Tracking Configuration and Defaults

| Setting | Default | Notes |
|---|---|---|
| `tracker_max_age_seconds` | `2.0` s | Timestamp-aware missed-track retention duration |
| `tracker_max_age_frames` | `30` frames | Frame-gap ceiling / fallback scaled by `sample_interval` |
| `tracker_min_hits` | `2` | Minimum observations (plus `has_high_conf`) to confirm a track |
| `tracker_iou_threshold` | `0.3` | Primary IoU gate for overlap association |
| `tracker_high_conf_threshold` | `0.45` | Minimum confidence for Stage 1 high-confidence matching & confirmation eligibility |
| `tracker_low_conf_threshold` | `0.15` | Stage 2 lower-confidence recovery & candidate retention floor |
| `tracker_candidate_min_confidence` | `None` | Optional lower candidate floor forwarded safely without changing primary confirmed detection thresholds |
| `tracker_max_center_distance_ratio` | `0.22` | Max frame-diagonal normalized center shift for spatial continuation |
| `tracker_ambiguity_margin` | `0.12` | Score margin flagging competing nearby associations |

---

## 9. Files Modified

- `backend/app/core/config.py`
- `backend/app/schemas/pipeline.py`
- `backend/app/api/pipeline.py`
- `backend/app/engines/tracking/tracker.py`
- `backend/app/services/pipeline_orchestrator.py`
- `tests/unit/test_phase4a_temporal_tracking.py` (added)
- `docs/final_development/phase_04a_temporal_tracking.md` (added)
- `docs/final_development/requirements_gap_analysis.md` (updated)

---

## 10. Tests Executed and Actual Results

1. **Phase 4A, CV, Phase 3C/3B/3A, and Model Unit Tests**:
   ```
   .venv\Scripts\python.exe -m pytest tests\unit\test_phase4a_temporal_tracking.py tests\unit\test_cv_and_geolocation.py tests\unit\test_phase3c_selective_tiled_inference.py tests\unit\test_phase3b_adaptive_sampling.py tests\unit\test_phase3a_detection_baseline.py tests\unit\test_models_and_exports.py -v
   ```
   - **Result:** `29 passed in 29.87s` (`5/5` Phase 4A, `7/7` CV/geolocation, `6/6` Phase 3C, `4/4` Phase 3B, `4/4` Phase 3A, `3/3` models/exports).
   - Verified 1 pole across frames, closely spaced & overlapping distinct poles with 1-to-1 invariant, short interruptions (`temporarily_lost` -> `recovered`), low-conf recovery vs isolated low-conf / single-observation candidates, irregular adaptive sampling bursts, timestamp-aware expiration, rapid pan spatial continuation (`IoU=0`), cross-clip separation, ambiguity logging, determinism, missing-timestamp fallback, JSONL chronological replay (`reconstruct_tracks_from_detections_jsonl`), and end-to-end FFmpeg/orchestrator `tracking_quality_report.json` generation.

2. **API & Pipeline Integration Regression Tests**:
   ```
   .venv\Scripts\python.exe -m pytest tests\integration\test_pipeline_and_api.py tests\integration\test_new_endpoints_and_security.py -v
   ```
   - **Result:** `6 passed, 1 warning in 39.79s` (`4/4` `test_pipeline_and_api.py`, `2/2` `test_new_endpoints_and_security.py`; `StarletteDeprecationWarning` on `httpx` in `starlette.testclient`).

---

## 11. Remaining Limitations & Real-World Validation Requirements

- **No ground-truth identity-switch / MOTA metrics yet**: `tracking_quality_report.json` explicitly marks `identity_switch_accuracy_measured: False`; annotated field videos with physical pole identity labels are required to measure true IDF1/HOTA/ID-switch rates across dense urban feeders and fast camera yaw turns.
- **Cross-clip & intra-clip track re-association**: Track count in `tracking_quality_report.json` is not physical pole count; tracks broken across longer occlusions (`> tracker_max_age_seconds`) or clip boundaries rely on Phase 4B physical asset consolidation (`asset_associator.py`).

---

## 12. Readiness for Phase 4B

**Ready for Phase 4B (Physical Pole Asset Association, Deduplication, and Observation Selection).**  
Within-clip temporal tracking now preserves rich timestamp-aware provenance, lifecycle states, ambiguous association flags, isolated/short-lived candidates, deterministic JSONL replay, and `tracking_quality_report.json` diagnostics cleanly without altering downstream `associate_physical_assets()` contracts.
