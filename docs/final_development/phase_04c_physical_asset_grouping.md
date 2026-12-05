# Phase 4C — Physical Pole Deduplication and Conflict-Safe Asset Grouping

> **Date:** 2026-12-06  
> **Previous Phases:** Phase 4A (`docs/final_development/phase_04a_temporal_tracking.md`), Phase 4B (`docs/final_development/phase_04b_tracklet_association.md`)  
> **Scope:** Conflict-safe component-level physical asset grouping, deterministic internal identity contract, meaningful identity evidence validation, retention of uncertain/single-observation candidates, export visibility, and `physical_asset_grouping_report.json` diagnostics.

---

## 1. Existing Asset Association Behavior Reviewed

- **`backend/app/engines/tracking/asset_associator.py`**: Previously grouped tracks directly into `PhysicalPoleAsset` objects sequentially, falling back to permissive greedy IoU/center merges when Phase 4B tracklet association was disabled, and silently discarding unconfirmed tracks whenever confirmed tracks were present (`if not candidate_tracks and tracks: candidate_tracks = list(tracks)`).
- **`backend/app/repositories/pipeline_repository.py` & `backend/app/engines/export/gis_exporter.py`**: Persisted `PhysicalAsset.association_status`, yet `build_asset_export_rows()` and `CSV_FIELDS` omitted `association_status`, hiding whether an exported asset row was confident, cross-clip uncertain, a potential duplicate, or a single observation.

---

## 2. Actual Problems Identified

1. **Silent dropping of unconfirmed & single-observation candidates**: When confirmed multi-hit tracks existed alongside single-observation or low-confidence candidates, `associate_physical_assets()` filtered out unconfirmed tracks.
2. **Legacy greedy merging lacked transitive component conflict protection**: Disabling experimental Phase 4B tracklet association left a greedy legacy path that did not validate pairwise conflicts across multi-member components or guard against correlated non-identifying signals.
3. **Lack of deterministic physical identity contract & observation audit**: `PhysicalPoleAsset` lacked a deterministic content-derived `internal_asset_id`, explicit 5-state `identity_resolution_status`, observation ID tracking, and full-view/top-view coverage flags (`has_full_view_evidence`, `has_top_view_evidence`).
4. **No `physical_asset_grouping_report.json` or track/observation ownership map**: No audit trail verified `unassigned_observations == 0` or `duplicate_observation_assignments == 0` or separated resolved assets from unresolved candidates.

---

## 3. Changes Implemented

1. **Physical Asset Identity Contract & Conflict-Safe Grouping Engine (`backend/app/engines/tracking/asset_associator.py`)**:
   - Extended `PhysicalPoleAsset` (preserving full positional compatibility on its initial attributes) with `internal_asset_id`, `supporting_tracklet_ids`, `observation_ids`, `session_id`, `source_clip_indices`, `first/last_timestamp_ms`, `first/last_global_frame`, `first/last_source_frame`, `identity_resolution_status`, `has_full_view_evidence`, `has_top_view_evidence`, `conflict_track_ids`, and `full_view/top_view_observation_refs`.
   - Implemented `resolve_asset_grouping_config()`, `group_physical_pole_assets()`, `_evaluate_group_merge_evidence()`, `build_physical_asset_grouping_report()`, and `save_physical_asset_grouping_artifacts()`.
2. **Configuration & Orchestrator Integration (`backend/app/core/config.py`, `backend/app/schemas/pipeline.py`, `backend/app/api/pipeline.py`, `backend/app/services/pipeline_orchestrator.py`)**:
   - Added backward-compatible options (`conflict_safe_asset_grouping_enabled=True`, `asset_grouping_auto_merge_enabled=False`, `asset_grouping_min_meaningful_evidence=2`, `asset_grouping_auto_merge_threshold=0.72`, `asset_grouping_ambiguity_margin=0.10`, `asset_grouping_retain_unconfirmed=True`).
   - Wired `group_physical_pole_assets()` into `asset_association_and_views`, persisting `assets/physical_asset_grouping_report.json`, `assets/asset_grouping_decisions.jsonl`, and `assets/track_and_observation_asset_map.json`.
3. **Repository & Exporter Candidate Status Visibility (`backend/app/repositories/pipeline_repository.py`, `backend/app/engines/export/gis_exporter.py`)**:
   - Ensured `save_physical_asset_bundle()` marks `review_required=True` whenever `identity_resolution_status != "resolved"`.
   - Added `association_status` to `build_asset_export_rows()` and `CSV_FIELDS` so unresolved candidates are never silently presented as verified physical poles (without modifying the unified 115-column Excel schema or populating external MSEDCL IDs `id`/`nin`/`pole_number_id`).

---

## 4. Physical Asset Identity Contract

- **Internal vs Survey vs External IDs**:
  - `internal_asset_id`: Deterministic SHA-256 hash (`pole_int_<16hex>`) computed strictly over sorted canonical observation signatures (`session_id`, clip, source/global frames, bbox), remaining identical across repeated runs on unchanged persisted observations.
  - `asset_id` (`POLE-0001`..): Human-readable sequential survey-local identifier stored in `PhysicalAsset.asset_code` (not inferred as electrical route order, and kept distinct from external MSEDCL `pole_number_id`, `id`, and `nin`).
- **Explicit 5-state `identity_resolution_status`**:
  - `resolved` -> mapped to compatible `association_status="confident"`, `review_required=False`.
  - `requires_identity_review` -> cross-clip, ambiguous link, or tracker ambiguity (`association_status="ambiguous_requires_review"`, `review_required=True`).
  - `possible_duplicate` -> borderline unmerged duplicate candidate (`association_status="potential_duplicate"`, `review_required=True`).
  - `insufficient_evidence` -> single-observation or unconfirmed candidate (`association_status="single_observation"` / `"ambiguous_requires_review"`, `review_required=True`).
  - `conflicting_association` -> candidate involved in a blocked hard/transitive identity conflict (`association_status="ambiguous_requires_review"`, `review_required=True`).

---

## 5. Conflict-Safe Grouping Strategy & Meaningful Evidence

- **Unconditional Component-Level Conflict Guards (`conflict_safe_enabled=True`)**:
  - Rejects cross-session merges (`session_id` mismatch).
  - Re-verifies ALL pairwise combinations `(u in grp_a, v in grp_b)` against known hard identity conflicts and shared `(source_clip_index, source_frame_index)` / same-clip frames—blocking transitive chains even when Phase 4B pairwise `accepted_links` are provided.
  - Prevents legacy fallback paths from overriding hard conflicts even when experimental auto-merge is disabled.
- **Meaningful Physical Identity Evidence (`_evaluate_group_merge_evidence`)**:
  - Requires `>= min_meaningful_evidence` (default `2`) independent physical identity factors including strong `spatial_motion_continuity` (`>= 0.50`) paired with `structural_geometry_consistency` or strongly aligned `supported_viewpoint_transition` (`spatial >= 0.60`), or spatial-backed `appearance_with_spatial_alignment`.
  - Rejects merges supported only by drone GPS proximity, predicted class, box size, temporal proximity, recording continuity, consecutive track IDs, or appearance alone; does not treat modest drone GPS drift alone as a physical mismatch when spatial/structural continuity holds.

---

## 6. Nearby Pole Protection, Uncertain Candidates & Observation Provenance

- Distinct consolidated poles sharing an original frame form a hard conflict pair preserved in `conflict_track_ids` and excluded from grouping.
- Unsupported `full_to_top` / `top_to_full` transitions (`spatial < 0.60`) are NOT forced into one asset; close candidates flag `possible_duplicate` while retaining separate observation lists.
- Single-observation, isolated low-confidence, and ambiguous tracks are retained in the inventory with exact 1-to-1 observation ownership (`unassigned_observations == 0`, `duplicate_observation_assignments == 0`), preserving full-view (`has_full_view_evidence`) and top-view (`has_top_view_evidence`) observation references cleanly for downstream `view_selector.py` and Phase 5.

---

## 7. Configuration & Experimental Defaults

| Setting | Default | Purpose / Rollout Policy |
|---|---|---|
| `conflict_safe_asset_grouping_enabled` | `True` | Hard conflict & component checks enforced unconditionally |
| `asset_grouping_auto_merge_enabled` | `False` | Opt-in until validated on annotated field surveys |
| `asset_grouping_min_meaningful_evidence` | `2` | Minimum meaningful physical identity signals required |
| `asset_grouping_auto_merge_threshold` | `0.72` | Experimental conservative merge threshold |
| `asset_grouping_ambiguity_margin` | `0.10` | Competing candidate ambiguity margin |
| `asset_grouping_retain_unconfirmed` | `True` | Prevents silent removal of single-frame/low-conf candidates |

---

## 8. Files Modified

- `backend/app/core/config.py`
- `backend/app/schemas/pipeline.py`
- `backend/app/api/pipeline.py`
- `backend/app/engines/tracking/asset_associator.py`
- `backend/app/repositories/pipeline_repository.py`
- `backend/app/engines/export/gis_exporter.py`
- `backend/app/services/pipeline_orchestrator.py`
- `tests/unit/test_phase4c_physical_asset_grouping.py` (added)
- `docs/final_development/phase_04c_physical_asset_grouping.md` (added)
- `docs/final_development/requirements_gap_analysis.md` (updated)

---

## 9. Tests Executed and Actual Results

1. **Phase 4C, 4B, 4A, CV, Phase 3C/3B/3A, and Model/Export Unit Tests**:
   ```
   .venv\Scripts\python.exe -m pytest tests\unit\test_phase4c_physical_asset_grouping.py tests\unit\test_phase4b_tracklet_association.py tests\unit\test_phase4a_temporal_tracking.py tests\unit\test_cv_and_geolocation.py tests\unit\test_phase3c_selective_tiled_inference.py tests\unit\test_phase3b_adaptive_sampling.py tests\unit\test_phase3a_detection_baseline.py tests\unit\test_models_and_exports.py -v
   ```
   - **Result:** `38 passed in 41.55s` (`4/4` Phase 4C, `5/5` Phase 4B, `5/5` Phase 4A, `7/7` CV/geolocation, `6/6` Phase 3C, `4/4` Phase 3B, `4/4` Phase 3A, `3/3` models/exports).
   - Verified component-level & transitive conflict prevention on mocked pre-accepted links, correlated weak-evidence rejection, unconditional legacy conflict guards, cross-session isolation, valid vs unsupported `full_to_top` associations, single-observation retention, stable `internal_asset_id` determinism, 1-to-1 `track_to_asset` & `observation_to_asset` mapping (`0` unassigned / `0` duplicates), `physical_asset_grouping_report.json` metrics, and exporter `association_status` + `review_required` propagation.

2. **API & Pipeline Integration Regression Tests**:
   ```
   .venv\Scripts\python.exe -m pytest tests\integration\test_pipeline_and_api.py tests\integration\test_new_endpoints_and_security.py -v
   ```
   - **Result:** `6 passed, 1 warning in 40.08s` (`4/4` `test_pipeline_and_api.py`, `2/2` `test_new_endpoints_and_security.py`; `StarletteDeprecationWarning` on `httpx` in `starlette.testclient`).

---

## 10. Remaining Limitations & Real-World Validation Requirements

- **Ground-truth deduplication accuracy unmeasured**: `physical_asset_grouping_report.json` sets `physical_deduplication_accuracy_measured: False`. Measuring true physical pole recall, duplicate asset rate, and false-merge rate requires manually annotated physical identity datasets in **Phase 4D**.
- **Re-run database UUID persistence**: Database row UUIDs (`PhysicalAsset.id`) still regenerate upon pipeline re-execution inside `clear_run_inference_results()`; `internal_asset_id` provides deterministic content identity when finalized observations match.

---

## 11. Readiness for Phase 4D

**Ready for Phase 4D (Physical Asset Ground-Truth Evaluation and Tracking/Deduplication Benchmarking).**  
Conflict-safe physical asset grouping, deterministic internal IDs, 5-state resolution taxonomy, observation provenance preservation, and structured `physical_asset_grouping_report.json` artifacts are integrated cleanly across pipeline and export consumers.
