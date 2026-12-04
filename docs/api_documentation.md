# REST API Documentation

Base prefix: `/api/v1` (bound to `127.0.0.1:8000` by default). Interactive OpenAPI docs are available at `/docs`.

## 1. Existing Endpoints (Preserved)

- `GET /` — Service welcome & version
- `GET /api/v1/health` — Application and FFmpeg/FFprobe availability
- `POST /api/v1/substations`, `GET /api/v1/substations`, `GET /api/v1/substations/{substation_id}`
- `POST /api/v1/substations/{substation_id}/feeders`, `GET /api/v1/substations/{substation_id}/feeders`
- `GET /api/v1/workspaces/{workspace_id}`
- `POST /api/v1/workspaces/{workspace_id}/surveys`, `GET /api/v1/workspaces/{workspace_id}/surveys`

## 2. Input & Model Readiness Endpoints

- `POST /api/v1/surveys/{survey_id}/input-folder` — Register and validate survey directory path.
- `POST /api/v1/surveys/{survey_id}/scan` — Scan registered folder and persist `input_manifest.json` + source records.
- `GET /api/v1/surveys/{survey_id}/input-validation` — Retrieve saved input manifest.
- `GET /api/v1/models/availability?device=cpu` — Inspect `configs/models.yaml` weights, architecture modules, and ML runtime availability.

## 3. Pipeline Processing Endpoints

- `POST /api/v1/surveys/{survey_id}/process` (`202 Accepted`) — Submit background job (`prepare_only`, `device`, `sample_interval`, `logical_merge_only`, `target_stage`, `probe_packets`).
- `POST /api/v1/surveys/{survey_id}/resume` (`202 Accepted`) — Resume from validated completed stages.
- `POST /api/v1/surveys/{survey_id}/retry` (`202 Accepted`) — Retry failed stages while reusing valid prior outputs.
- `GET /api/v1/surveys/{survey_id}/jobs` — List jobs for a survey run.
- `GET /api/v1/jobs/{job_id}` — Poll job status, progress percentage, and stage-level results.
- `POST /api/v1/jobs/{job_id}/cancel` — Request graceful cancellation.

## 4. Assets, Evidence & Manual Review

- `GET /api/v1/surveys/{survey_id}/assets` — List deduplicated physical pole assets.
- `GET /api/v1/surveys/{survey_id}/assets/review-required` — List assets flagged for manual review.
- `GET /api/v1/assets/{asset_id}` — Detailed asset record (observations, geolocation diagnostics, class probabilities, attributes, review history).
- `GET /api/v1/assets/{asset_id}/images/{view_type}` — Download `top_view` or `classification_view` JPEG crop (path-traversal protected).
- `POST /api/v1/assets/{asset_id}/review` — Record authorized review decision (`approved`, `corrected`, `rejected`).

## 5. Exports & Reports

- `GET /api/v1/surveys/{survey_id}/exports` — List generated export artifacts.
- `GET /api/v1/surveys/{survey_id}/exports/{export_format}/download` — Download `xlsx`, `csv`, `kml`, `geojson`, `json`, or `report` (path-traversal protected).
- `GET /api/v1/surveys/{survey_id}/report` — Retrieve `processing_report.json`.

## 6. Security Notice for Future Network Deployment

Local development binds to `127.0.0.1` without authentication. Before exposing this API over any network:
- Enforce authentication (OAuth2/JWT or mTLS) and role-based authorization (especially on `/review`, `/process`, and `/input-folder`).
- Restrict `source_folder` registration to configured root directories.
- Terminate TLS at a reverse proxy and disable wildcard/dev CORS origins.
