# Frontend Architecture — MSEDCL Asset Intelligence

## 1. Technology Stack

- **Framework**: Next.js 16 (App Router) with React 19 and TypeScript (`strict: true`).
- **Styling & UI Primitives**: Tailwind CSS v4 + `@base-ui/react` (`shadcn` base-nova style) + Lucide icons.
- **Theme**: Enterprise light mode default (navy `#0f172a`/`#1e3a5f`, slate, white) with green/amber/red engineering status tokens and optional dark mode toggle.

## 2. Directory Structure

```text
frontend/
├── app/
│   ├── layout.tsx                      # Root shell with SurveyContextProvider & AppShell
│   ├── globals.css                     # Theme variables & Tailwind v4 directives
│   ├── page.tsx                        # Operations Dashboard
│   ├── substations/                    # Substation list, creation/edit, feeder drill-down
│   ├── feeders/                        # Feeders list & HT/LT isolated workspace page
│   ├── surveys/                        # Survey runs list & 7-tab Survey Workspace
│   ├── processing/                     # Input Data & Processing Monitor entry
│   ├── video-telemetry/                # Merged Video Player, Master SRT & Sync Quality
│   ├── assets/                         # Asset Inventory & Individual Asset Dossier
│   ├── review/
│   │   ├── geolocation/                # Neighbouring GPS window review & offline plot
│   │   └── classification/             # Hierarchical class probability & audit review
│   ├── models/                         # Model availability, config validation, test-load
│   ├── reports/                        # Excel preview, GIS map, artifact downloads
│   ├── settings/                       # System & runtime configuration editor
│   └── health/                         # System diagnostics & report download
├── components/
│   ├── layout/                         # AppShell, SurveyContext
│   ├── shared/                         # StatusBadge, EmptyState, CoordinatePlot, SurveySelectorBar
│   ├── input/                          # FolderBrowserDialog, InputValidationPanel
│   ├── processing/                     # ProcessingConfigPanel, ProcessingMonitorPanel
│   ├── video/                          # VideoTelemetryPanel
│   ├── assets/                         # AssetInventoryPanel
│   ├── review/                         # GeolocationReviewPanel, ClassificationReviewPanel
│   └── exports/                        # ExportsAndExcelPanel
├── services/                           # Typed REST API client & domain service modules
├── types/                              # TypeScript interfaces matching FastAPI schemas
└── tests/                              # Automated frontend tests
```

## 3. State & Performance Design

- **Persistent Survey Context**: `SurveyContextProvider` stores the active Substation / Feeder / HT-LT Workspace / Survey Run in React context + `localStorage` so breadcrumb navigation and sidebar tabs retain context.
- **Server-Side Persistence & Lightweight Polling**: Job execution state is persisted in SQLite on the backend. `ProcessingMonitorPanel` polls `GET /api/v1/jobs/{jobId}` every 2.5 seconds only while a job is `pending` or `running`.
- **Low-Memory Streaming**: Large videos stream via HTTP `206 Partial Content` range requests; Master SRT rows paginate (25–50 rows/page); evidence thumbnails lazy-load.
