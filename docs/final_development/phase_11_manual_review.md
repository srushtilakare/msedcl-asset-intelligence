# Phase 11 — Manual Review and Correction

> **Status:** Implemented and verified (`test_phase11_review_and_regeneration.py`, `test_final_e2e_smoke.py`).

## Capabilities Delivered
- **Structured review reasons & evidence:** `PhysicalAssetDetail`, `ClassificationReviewPanel`, and `GeolocationReviewPanel` display explicit quality/confidence/entropy/context/identity/coordinate reasons alongside canonical full-view, top-view, alternative candidate frames, neighbor SRT window, and probability breakdown.
- **Authorized human corrections (`POST /assets/{id}/review`):**
  - Correct electrical class including manually verified `ht_lt_composite`.
  - Assign/correct `PSC` or `RSJ` material (strictly validated; rejects `PSJ` with HTTP `422`).
  - Correct latitude/longitude or verify coordinates (`coordinate_status="verified"`).
  - Switch to a better eligible full-pole frame (`reviewed_classification_view_frame`) copying cleanly to `classification_view_manual_f{frame}.jpg` without altering `full_view.jpg` or original crops.
  - Record `approved`, `corrected`, `flagged_duplicate`, `unresolved`, or `rejected` with full audit trail (`Audit[...]` & `PrevStatus[...]`) while preserving unrelated unresolved flags (e.g., classifying an asset without coords keeps coordinate review open).
- **Zero-inference export regeneration (`POST /surveys/{id}/exports/regenerate`):** Re-routes corrected assets across HT/LT/DTC/HTLT workbooks, image folders, and ZIPs directly from SQLite in both `draft_include_proposed` and `approved_only` policies without re-running detection or classification.
