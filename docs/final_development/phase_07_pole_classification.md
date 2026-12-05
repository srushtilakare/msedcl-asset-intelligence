# Phase 7 — Intelligent Multi-Observation Pole Classification, Uncertainty Handling and Classification Benchmarking

> **Status:** Implemented and verified on focused Phase 7 tests (`6/6`), full unit test suite (`116/116`), and full integration test suite (`8/8`). Real labeled field-footage classification & calibration benchmarking (`11kv_pole`, `33kv_pole`, `lt_pole`, `dtc`, and manual `ht_lt_composite` validation) remains pending on the second testing laptop.  
> **Prerequisites:** Phase 0 through Phase 6 completed and verified cleanly.

---

## 1. Existing Pole Classification Limitations Identified
1. `classify_physical_pole` ran only on the single primary crop in the survey orchestrator (`multi_observation_k=1` default), with no cross-observation diversity checks or near-duplicate suppression.
2. No quality-weighted fusion existed to keep degraded/blurred crops with spuriously high model confidence from dominating sharper observations.
3. No structured uncertainty metrics (top-2 margin, normalized entropy, weighted multi-observation agreement, hierarchical head checks, or `unsupported_class_suspected` pathways for unmodeled HT-LT composite poles) were computed or persisted.
4. No optional external temperature scaling or NLL/Brier/ECE calibration validation existed, and `ManualReviewRequest.reviewed_class` rejected `ht_lt_composite`.
5. No standalone offline Experiment A–F benchmarking framework existed to isolate physical-asset metrics from image-level crops.

## 2. Classification & Checkpoint Compatibility Audit
- Preserved `configs/models.yaml` (`HierarchicalConvNeXtFull`, `384x768` RGB, ImageNet normalization, classes `11kv_pole`, `33kv_pole`, `dtc`, `lt_pole`) and `hier_convnext.py` without retraining, replacing weights, or inventing extra classification heads.
- Preserved `pole_material` (`models/attributes/pole_material/best.pth`, `required: false`, `{0: "rsj", 1: "psc"}`) cleanly with safe handling when weights are absent.

## 3. Diverse Multi-Observation Selection Methodology (`multi_observation_selector.py`)
- Anchors on Phase 5A canonical `classification_view` (`full_view.jpg` / unannotated `classification_view.jpg`).
- Selects bounded additional candidate observations strictly from the same physical asset (`PhysicalPoleAsset.observations`) via `select_diverse_classification_observations()`, reusing `BoundedFrameCache` and unannotated crop loading.
- Filters out:
  - Observations belonging to a different `session_id` (`unrelated_session_rejected`).
  - Top-view-only compact crops (`top_view_only_excluded`).
  - Tile-edge fragments (`tile_edge_fragment_rejected`).
  - Invalid/low-quality/severely blurred crops via Phase 6 `assess_image_degradation()` (`below_min_quality_or_severe_blur`).
  - Near-duplicate frames or original/enhanced variants via frame/temporal distance, bbox IoU, and normalized crop correlation (`near_identical_appearance_and_geometry`).

## 4. Candidate Bounding & Cost Control (`classification_config.py`)
- Added four profiles in `resolve_classification_config()`: `baseline` (default, single primary observation, `0.60` confidence), `fast` (`max_observations=2`), `balanced` (`max_observations=3`), and `accuracy_priority` (`max_observations=5`), enforcing `classification_max_calls_per_asset` and per-observation cooperative cancellation checks.

## 5. Multi-Observation Fusion Design (`pole_classifier.py`)
Implemented and verified four explicit fusion modes in `classify_physical_pole()`:
- `primary_only`: Preserves legacy single-observation behavior (`baseline`).
- `uniform_average`: Arithmetic mean over valid selected observations.
- `quality_weighted`: Weights each observation by bounded crop quality, diversity score, and fallback penalty, protecting sharper views from high-confidence degraded frames.
- `robust_consensus`: Outlier-trimmed weighted fusion when `>= 3` observations exist plus weighted agreement calculation (`observation_agreement`).

## 6. Hierarchical Model Diagnostics
- `_assess_hierarchical_diagnostics()` inspects parent-group (`ht`, `dtc`, `lt_pole`) and conditional HT voltage (`11kv_pole`, `33kv_pole`) head outputs **only** when exposed via `raw_head_outputs` (otherwise `hierarchical_heads_available: False` without fabricating heads).
- Flags `hierarchical_parent_disagreement` and `hierarchical_voltage_ambiguity` cleanly for review.

## 7. Probability Calibration & Reliability Evaluation (`calibration.py`)
- `load_external_calibration()` & `apply_temperature_to_probabilities()`: Optional external scalar temperature scaling in log-space (`p^(1/T) / Z`) with automatic guard refusing double-calibration whenever `spec.calibration.enabled` is already active (`checkpoint_or_spec_calibrated`).
- `compute_calibration_metrics()` & `fit_temperature_calibration()`: Computes NLL, multi-class Brier score, ECE, and 10-bin reliability tables without altering model weights.

## 8. Uncertainty Estimation & Review Decision Policy
Every asset receives `top2_margin`, `entropy`, `observation_agreement`, `classification_status` (`accepted_prediction`, `uncertain_review_required`, `observation_disagreement`, `contextual_mismatch`, `unsupported_class_suspected`, `insufficient_image_quality`, `classification_unavailable`), detailed `review_reasons`, and preserves prior Phase 5A/5B/6 quality flags (`review_required`). Experimental multi-observation default thresholds (`0.75` confidence, `0.15` margin, `0.67` weighted agreement, `0.82` normalized entropy) are labeled clearly as initial uncalibrated defaults pending real survey calibration.

## 9. Contextual Consistency Rules
Preserves `evaluate_contextual_consistency()` checking HT/LT feeder workspace expectations against predictions (`lt_pole` in HT workspace, `11kv_pole`/`33kv_pole` in LT workspace) — flagging `contextual_mismatch=True` and `review_required=True` while never overriding model outputs silently.

## 10. Unsupported & Composite Class Readiness (`ht_lt_composite`)
- Model never fabricates `ht_lt_composite` predictions.
- High normalized entropy (`>= max_entropy_threshold`) combined with dual HT (`11kv_pole` + `33kv_pole` >= `0.25`) and LT (`lt_pole` >= `0.25`) probability mass triggers `unsupported_class_suspected=True` and `classification_status="unsupported_class_suspected"` for manual review.
- `ManualReviewRequest.reviewed_class` (`backend/app/schemas/pipeline.py`) now accepts `"ht_lt_composite"`.
- Explicitly notes that entropy/margin checks are heuristic uncertainty signals, not a validated OOD detector.

## 11. Pole Material Classification Handling (`attribute_inference.py`)
- Added `normalize_pole_material_value()` preserving the trained lowercase `configs/models.yaml` contract (`psc` / `rsj`) alongside uppercase `"PSC"` / `"RSJ"` display readiness while explicitly rejecting malformed spellings such as `"PSJ"`.
- Missing optional weights (`models/attributes/pole_material/best.pth`) continue reporting `availability_status="unavailable"` without fabrication.

## 12. Interaction with Phase 5A & Phase 6
- Consumes Phase 5A canonical full-pole selections cleanly without altering selection rules or overwriting `full_view.jpg`.
- Cooperates with Phase 6 `classification_input_policy` (`original_only` default, `enhanced_if_accepted`), preventing original+enhanced copies of the same frame from voting twice and skipping material model enhancements by default.

## 13. Pipeline Orchestration, Error Isolation & Provenance (`pipeline_orchestrator.py`)
- Integrated `classification_config`, `enhancement_config`, bounded `frame_cache`, and cooperative cancellation cleanly into `geolocation_and_classification`.
- Wrapped per-observation adapter calls and probability validation (`validate_and_normalize_prediction`) to isolate NaN/malformed/runtime errors cleanly without aborting surveys.
- Recorded full provenance (`classification_observation_predictions.jsonl`, `classification_fusion_decisions.jsonl`, `classification_quality_report.json`, `classification_review_summary.csv`).

## 14. Offline Classification Benchmarking Framework & CLI (`classification_evaluator.py`, `scripts/evaluate_pole_classification.py`)
- Implemented paired **Experiments A–F** over identical physical assets and ground truth:
  - A: `experiment_a_single_original`
  - B: `experiment_b_single_enhanced`
  - C: `experiment_c_multi_uniform_original`
  - D: `experiment_d_multi_quality_weighted_original`
  - E: `experiment_e_multi_quality_weighted_enhanced`
  - F: `experiment_f_uncertainty_review_policy`
- Strictly separates grouped physical-asset metrics from image-level metrics, computes selective classification accuracy vs coverage/review rate and `11kv_pole`/`33kv_pole` confusion pairs, tracks A-to-D/F prediction flips (`classification_prediction_changes.csv`), and persists `classification_available: False` cleanly when model weights are absent.

## 15. Files Created & Modified
- **Created:**
  - `backend/app/engines/classification/classification_config.py`
  - `backend/app/engines/classification/calibration.py`
  - `backend/app/engines/classification/multi_observation_selector.py`
  - `backend/app/engines/classification/classification_evaluator.py`
  - `scripts/evaluate_pole_classification.py`
  - `tests/unit/test_phase7_pole_classification.py`
  - `docs/final_development/pole_classification_guide.md`
  - `docs/final_development/phase_07_pole_classification.md`
- **Modified:**
  - `backend/app/core/config.py`
  - `backend/app/schemas/pipeline.py`
  - `backend/app/api/pipeline.py`
  - `backend/app/engines/classification/pole_classifier.py`
  - `backend/app/engines/classification/attribute_inference.py`
  - `backend/app/services/pipeline_orchestrator.py`
  - `docs/final_development/requirements_gap_analysis.md`

## 16. Exact Verification Results
- **Phase 7 Focused Unit Tests:** `.\.venv\Scripts\python.exe -m pytest tests/unit/test_phase7_pole_classification.py -v` -> **`6 passed` in 3.31s** (zero failures, zero skipped).
- **Full Unit Suite:** `.\.venv\Scripts\python.exe -m pytest tests/unit -q` -> **`116 passed` (1 warning) in 93.38s** (zero failures, zero skipped).
- **Full Integration Suite:** `.\.venv\Scripts\python.exe -m pytest tests/integration -q` -> **`8 passed` (1 warning) in 68.63s** (zero failures, zero skipped).

## 17. Known Limitations & Remaining Field Validation Work
- Real labeled field accuracy of `pole_classifier` across Experiments A–F and real survey footage has **not** yet been measured on this machine and remains pending on the second testing laptop via `scripts/evaluate_pole_classification.py`.
- `pole_material` (`models/attributes/pole_material/best.pth`) weights remain absent (`unavailable` at runtime).
- `baseline` remains the default classification profile until empirical gains from `balanced` / `quality_weighted` fusion and calibrated uncertainty thresholds are confirmed on real labeled MSEDCL poles.
- **Preserved:** No Excel 115-column export workbook changes (Phase 8), no model training/weights edits, no Git commits/pushes.
