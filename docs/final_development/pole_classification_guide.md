# MSEDCL Pole Classification, Multi-Observation Fusion, Uncertainty & Benchmarking Guide

> **Scope:** Phase 7 operational & benchmarking guide for `pole_classifier` (`11kv_pole`, `33kv_pole`, `lt_pole`, `dtc`), optional `pole_material` (`PSC`/`RSJ`), external temperature calibration, and offline Experiment A–F benchmarking.

---

## 1. Deployed Electrical Classifier & Model Contract

The deployed electrical pole classifier in `configs/models.yaml` is `pole_classifier` (`HierarchicalConvNeXtFull`, weights at `models/classification/pole_type/best.pt`, `384x768` RGB with ImageNet normalization).

- **Trained classes:** `11kv_pole`, `33kv_pole`, `lt_pole`, `dtc`
- **No model retraining or replacement:** Phase 7 preserves existing weights and architecture completely.
- **No prediction fabrication:** Unknown classes (including `ht_lt_composite`), missing weights (such as optional `pole_material`), and missing/corrupted crops are never synthesized into fake predictions.

---

## 2. Classification Profiles & Backward Compatibility

Configured via `backend/app/core/config.py`, `.env.example`, or per-run API parameters (`classification_profile`, `multi_observation_classification_enabled`, `classification_max_observations`, `classification_fusion_method`):

| Profile | Default Multi-Obs | Max Observations | Max Calls / Asset | Default Fusion Method | Intended Use |
|---|---|---|---|---|---|
| `baseline` *(default)* | Disabled (`False`) | `1` | `1` | `quality_weighted` | Preserves pre-Phase-7 single primary observation behavior & `0.60` threshold cleanly. |
| `fast` | Disabled (`False`, or max 2 when explicitly enabled) | `2` | `2` | `quality_weighted` | Low-overhead runtime with Phase 7 uncertainty/status & diagnostics. |
| `balanced` | Enabled (`True`) | `3` | `3` | `quality_weighted` | Recommended default once validated on the second laptop; bounded cost with diverse multi-view fusion. |
| `accuracy_priority` | Enabled (`True`) | `5` | `5` | `quality_weighted` | Maximum diverse multi-observation aggregation for benchmark comparisons or challenging urban corridors. |

> **Important:** `baseline` remains the out-of-the-box default until multi-observation fusion and uncertainty thresholds are benchmarked against real manually verified MSEDCL survey footage on the second laptop.

---

## 3. Diverse Observation Selection & Anti-Duplicate Rules

Implemented in `backend/app/engines/classification/multi_observation_selector.py`:

1. **Primary anchor first:** Starts with the canonical Phase 5A `classification_view` (`full_view.jpg` / unannotated `classification_view.jpg`).
2. **Strict ownership & isolation:** Rejects observations belonging to another `session_id` (`unrelated_session_rejected`).
3. **Top-view & tile fragment exclusion:** Excludes top-view-only compact square crops (`top_view_only_excluded`) and edge-truncated tile fragments (`tile_edge_fragment_rejected`) so top-view images remain dedicated to Phase 5B/5C geolocation.
4. **Quality gating:** Rejects observations flagged by Phase 6 `assess_image_degradation` as invalid, below `classification_min_observation_quality`, or `severe_blur`.
5. **Diversity & near-duplicate suppression:** Prevents adjacent duplicate frames or original+enhanced pairs of the same observation from voting twice using minimum frame separation, minimum temporal separation, bounding-box IoU + normalized crop correlation checks (`near_identical_appearance_and_geometry`).
6. **Bounded budget:** Enforces `classification_max_observations` and `classification_max_calls_per_asset` strictly, checking cancellation hooks per observation.

---

## 4. Fusion Methods (`uniform_average`, `quality_weighted`, `calibrated_log_odds`, `robust_consensus`)

Implemented in `backend/app/engines/classification/pole_classifier.py`:

- **`quality_weighted` *(default for multi-obs)*:** Weights each observation by bounded crop quality, diversity bonus, and fallback attenuation, normalized to unit probability simplex. Prevents a degraded/dark frame with an accidental `0.99` confidence from overriding sharper clear observations.
- **`uniform_average`:** Simple unweighted arithmetic mean over valid selected observations (for clean Experiment C ablation comparison).
- **`calibrated_log_odds`:** Quality-weighted average in log-probability space followed by softmax normalization; dampens extreme uncalibrated spikes cleanly.
- **`robust_consensus`:** Trims outlier observations on median L1 distance to the initial quality-weighted consensus distribution when `>= 3` observations exist and tracks weighted vote agreement ratio (`agreement_ratio`).

---

## 5. Uncertainty, Hierarchical Diagnostics & Composite Handling

Every asset receives structured status and review diagnostics (`AssetClassificationResult` and `classification_fusion_decisions.jsonl`):

- **Statuses:**
  - `accepted_prediction`
  - `uncertain_review_required`
  - `observation_disagreement`
  - `contextual_mismatch`
  - `unsupported_class_suspected`
  - `insufficient_image_quality`
  - `classification_unavailable`
- **Review triggers:**
  - `low_confidence`: top fused probability `< min_confidence` (`0.75` experimental default outside `baseline`)
  - `low_margin`: `top1 - top2 < low_margin_threshold` (`0.15` experimental default)
  - `multi_observation_disagreement`: weighted observation agreement `< min_weighted_agreement` (`0.67`)
  - `hierarchical_parent_disagreement` / `hierarchical_voltage_ambiguity`: checked only when `HierarchicalConvNeXtFull` exposes `group_probs` (`ht`/`dtc`/`lt_pole`) or `voltage_probs` (`11kv_pole`/`33kv_pole`)
  - `network_context_mismatch`: e.g., `lt_pole` inside HT feeder or `11kv_pole`/`33kv_pole` inside LT feeder (preserves model output, sets `review_required=True`)
  - `prior_quality_review_preserved`: preserves Phase 5A/5B/6 upstream quality flags cleanly
  - **`unsupported_class_suspected` (HT-LT Composite Pathway):** High normalized entropy (`>= 0.82`) with non-trivial dual HT + LT mass (`p_ht >= 0.25` and `p_lt >= 0.25`) flags `unsupported_class_suspected=True` for human review (`POST /assets/{id}/review` accepts `"ht_lt_composite"`), **without** ever outputting a fabricated `ht_lt_composite` model prediction.
  - > **Limitation note:** Entropy/margin ambiguity checks are heuristic uncertainty indicators, not a trained out-of-distribution detector; manual review workflows are still essential for genuine HT-LT composite corridors until dedicated labeled training data exists.

---

## 6. Optional Pole Material (`PSC` / `RSJ`)

Implemented in `backend/app/engines/classification/attribute_inference.py`:

- Preserves the `configs/models.yaml` contract (`{0: "rsj", 1: "psc"}`) cleanly, validates against malformed typos (e.g., `"PSJ"` is rejected rather than propagated), and provides canonical `"PSC"` / `"RSJ"` display normalization.
- When `models/attributes/pole_material/best.pth` is missing, reports `availability_status="unavailable"` and keeps fields empty rather than fabricating material predictions.

---

## 7. Calibration & Offline Experiment A–F Benchmarking CLI

External temperature calibration (`backend/app/engines/classification/calibration.py`) fits a scalar temperature $T$ on validation predictions (`nll`, `brier_score`, `ece_10_bins`, 10-bin reliability table) ONLY when `configs/models.yaml` `calibration.enabled` is not already active (preventing duplicate temperature scaling).

Run the standalone offline benchmark CLI without starting the FastAPI server (`scripts/evaluate_pole_classification.py`):

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_pole_classification.py `
  --manifest path\to\verified_pole_ground_truth.json `
  --output-dir data\evaluation\phase7_benchmark `
  --models-config configs\models.yaml
```

### Paired Experiments Evaluated Identically Across Physical Assets
- **Experiment A (`experiment_a_single_original`):** Single Phase 5A crop (original)
- **Experiment B (`experiment_b_single_enhanced`):** Single crop + Phase 6 conservative enhancement (`enhanced_if_accepted`)
- **Experiment C (`experiment_c_multi_uniform_original`):** Multi-observation uniform average (original)
- **Experiment D (`experiment_d_multi_quality_weighted_original`):** Multi-observation quality-weighted fusion (original)
- **Experiment E (`experiment_e_multi_quality_weighted_enhanced`):** Multi-observation quality-weighted + conservative enhancement (`enhanced_if_accepted`)
- **Experiment F (`experiment_f_uncertainty_review_policy`):** Robust consensus + uncertainty review policy + optional temperature calibration

### Generated Artifacts
- **Per-survey outputs** (inside each survey run directory):
  - `classification_quality_report.json`
  - `classification_observation_predictions.jsonl`
  - `classification_fusion_decisions.jsonl`
  - `classification_review_summary.csv`
- **Offline benchmark outputs** (inside `--output-dir`):
  - `pole_classification_benchmark.json`
  - `classification_experiment_summary.csv`
  - `classification_per_class_metrics.csv`
  - `physical_asset_predictions.csv`
  - `classification_prediction_changes.csv`
  - `classification_review_metrics.csv`

> **Critical Evaluation Rule:** Image-level metrics and physical-asset-level metrics are always separated strictly. Never evaluate ungrouped random frames from the same pole as independent poles, and never extrapolate synthetic/dev-test counts to real-world model accuracy.
