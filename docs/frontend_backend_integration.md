# Frontend–Backend API Integration Matrix

Base URL: `NEXT_PUBLIC_API_URL` (defaults to `http://127.0.0.1:8000/api/v1`).

| Frontend Feature / Action | HTTP Method & Endpoint | Request / Params | Response / Handling |
| --- | --- | --- | --- |
| Operations Dashboard | `GET /dashboard` | — | Counts, recent surveys, system & model readiness |
| Substations CRUD | `GET / POST / PATCH /substations` | `{ name, code }` | Substation list, creation, update |
| Feeders & HT/LT Workspaces | `GET / POST /substations/{id}/feeders`, `GET / PATCH /feeders/{id}` | `{ name, code }` | Auto-creates HT & LT workspaces |
| Survey Runs | `GET /surveys`, `GET /surveys/{id}`, `POST /workspaces/{id}/surveys` | `{ name }` | Survey hierarchy, latest job, asset/export counts |
| Browse Local Folder | `GET /filesystem/browse` | `?path=...` | Permitted subdirectories, video/SRT counts |
| Register & Scan Folder | `POST /surveys/{id}/input-folder`, `POST /surveys/{id}/scan`, `GET /surveys/{id}/input-validation` | `{ folder_path }` | `InputValidationManifest` + metadata enrichment |
| Recording Sessions | `GET /surveys/{id}/sessions` | — | Sessions, merge/SRT/sync reports |
| Start / Resume / Retry / Cancel | `POST /surveys/{id}/{process,resume,retry}`, `POST /jobs/{id}/cancel` | `ProcessSurveyPayload` | Persistent `ProcessingJob` (`202 Accepted`) |
| Job Progress & Logs | `GET /jobs/{id}`, `GET /surveys/{id}/jobs`, `GET /jobs/{id}/logs` | `?tail=150` | Stage statuses, stats, errors, log tail |
| Video Streaming & Preview | `GET /surveys/{id}/sessions/{sid}/video`, `POST .../generate-preview` | `Range` header, `?preview=` | HTTP `206 Partial Content` video stream |
| Master SRT & Frame Lookup | `GET .../telemetry`, `GET .../frame-lookup` | `page`, `search`, `timestamp_ms` | Paginated telemetry & authoritative frame record |
| Model Readiness & Test Load | `GET /models/availability`, `POST /models/validate-config`, `POST /models/{name}/test-load` | `?device=` | Weights, architecture, runtime & load verification |
| Asset Inventory & Details | `GET /surveys/{id}/assets`, `GET /assets/{id}`, `GET /assets/{id}/images/{view}` | `top_view \| classification_view` | Deduplicated pole records & evidence JPEGs |
| Geolocation Neighbourhood | `GET /assets/{id}/geolocation-context` | `?window=6\|15\|30\|60` | Neighbouring SRT entries, distances, cluster flags |
| Manual Review | `POST /assets/{id}/review` | `ManualReviewRequest` | Audit record + updated verified/corrected asset |
| Excel Preview & Exports | `GET /surveys/{id}/excel-preview`, `POST .../exports/regenerate`, `GET .../artifacts`, `GET .../exports/{fmt}/download` | `xlsx\|csv\|kml\|geojson\|json\|report` | 5-sheet preview & path-guarded downloads |
| Settings & Diagnostics | `GET / PATCH /settings`, `GET /diagnostics`, `GET /diagnostics/report` | `RuntimeSettingsUpdate` | Live config, disk/binary/ML diagnostics |
