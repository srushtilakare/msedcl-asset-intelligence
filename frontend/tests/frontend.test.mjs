import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { registerHooks } from "node:module";
import { fileURLToPath, pathToFileURL } from "node:url";

const FRONTEND_ROOT = path.resolve(import.meta.dirname, "..");

registerHooks({
  resolve(specifier, context, nextResolve) {
    if (specifier.startsWith("./") && !path.extname(specifier) && context.parentURL) {
      const parentDir = path.dirname(fileURLToPath(context.parentURL));
      const tsPath = path.resolve(parentDir, `${specifier}.ts`);
      if (fs.existsSync(tsPath)) {
        return { url: pathToFileURL(tsPath).href, shortCircuit: true };
      }
    }
    return nextResolve(specifier, context);
  },
});

function createMockFetch(routes) {
  return async (url, options = {}) => {
    const method = (options.method || "GET").toUpperCase();
    const key = `${method} ${String(url)}`;
    for (const [pattern, handler] of routes) {
      if (key.includes(pattern)) {
        const res = await handler(url, options);
        return {
          ok: res.status >= 200 && res.status < 300,
          status: res.status,
          statusText: res.statusText || "OK",
          json: async () => res.body,
        };
      }
    }
    return {
      ok: false,
      status: 404,
      statusText: "Not Found",
      json: async () => ({ detail: `Unhandled mock route: ${key}` }),
    };
  };
}

test("All required App Router pages and modular components exist", () => {
  const requiredFiles = [
    "app/layout.tsx",
    "app/page.tsx",
    "app/substations/page.tsx",
    "app/substations/[substationId]/page.tsx",
    "app/feeders/page.tsx",
    "app/feeders/[feederId]/page.tsx",
    "app/surveys/page.tsx",
    "app/surveys/[surveyId]/page.tsx",
    "app/processing/page.tsx",
    "app/video-telemetry/page.tsx",
    "app/assets/page.tsx",
    "app/assets/[assetId]/page.tsx",
    "app/review/geolocation/page.tsx",
    "app/review/classification/page.tsx",
    "app/models/page.tsx",
    "app/reports/page.tsx",
    "app/settings/page.tsx",
    "app/health/page.tsx",
    "components/layout/AppShell.tsx",
    "components/layout/SurveyContext.tsx",
    "lib/storage.ts",
    "components/input/FolderBrowserDialog.tsx",
    "components/input/InputValidationPanel.tsx",
    "components/processing/ProcessingConfigPanel.tsx",
    "components/processing/ProcessingMonitorPanel.tsx",
    "components/processing/LiveInferencePanel.tsx",
    "components/video/AnnotatedInferenceVideoCard.tsx",
    "components/video/PlaybackSpeedControl.tsx",
    "components/video/VideoTelemetryPanel.tsx",
    "components/assets/AssetInventoryPanel.tsx",
    "components/review/GeolocationReviewPanel.tsx",
    "components/review/ClassificationReviewPanel.tsx",
    "components/exports/ExportsAndExcelPanel.tsx",
    "services/api.ts",
    "services/survey-service.ts",
    "services/processing-service.ts",
    "services/asset-service.ts",
    "services/model-service.ts",
    "services/export-service.ts",
  ];
  for (const rel of requiredFiles) {
    assert.ok(fs.existsSync(path.join(FRONTEND_ROOT, rel)), `Missing frontend file: ${rel}`);
  }
});

test("API client handles backend connectivity errors and HTTP detail payloads", async () => {
  const { apiRequest, ApiError, resolveApiUrl } = await import("../services/api.ts");
  assert.equal(
    resolveApiUrl("/api/v1/surveys/srv-1/exports/xlsx/download"),
    "http://127.0.0.1:8000/api/v1/surveys/srv-1/exports/xlsx/download"
  );
  assert.equal(
    resolveApiUrl("https://example.com/custom.xlsx"),
    "https://example.com/custom.xlsx"
  );
  const origFetch = globalThis.fetch;

  try {
    globalThis.fetch = async () => {
      throw new Error("ECONNREFUSED");
    };
    await assert.rejects(() => apiRequest("/dashboard"), /ECONNREFUSED/);

    globalThis.fetch = async () => ({
      ok: false,
      status: 409,
      statusText: "Conflict",
      json: async () => ({ detail: "Substation already exists." }),
    });
    await assert.rejects(
      () => apiRequest("/substations", { method: "POST", body: JSON.stringify({ name: "Sub" }) }),
      (err) => err instanceof ApiError && err.status === 409 && err.detail.includes("already exists")
    );
  } finally {
    globalThis.fetch = origFetch;
  }
});

test("Survey, Input, Processing, Model, Asset, Review, and Export services integrate cleanly", async () => {
  const origFetch = globalThis.fetch;
  globalThis.fetch = createMockFetch([
    ["GET http://127.0.0.1:8000/api/v1/dashboard", () => ({
      status: 200,
      body: {
        counts: { substations: 1, feeders: 1, workspaces: 2, ht_workspaces: 1, lt_workspaces: 1, survey_runs: 1, active_jobs: 0, completed_jobs: 1, failed_or_blocked_jobs: 0, identified_assets: 0, review_required_assets: 0 },
        system: { backend_status: "healthy", ffmpeg_available: true, ffprobe_available: true, inference_device: "cpu", resolved_device: "cpu", model_inference_ready: false, required_models_missing: ["pole_detector", "pole_classifier"] },
        recent_surveys: [],
      },
    })],
    ["POST http://127.0.0.1:8000/api/v1/substations/sub-1/feeders", () => ({
      status: 201,
      body: {
        id: "fdr-1",
        substation_id: "sub-1",
        name: "Feeder 01",
        code: "F01",
        created_at: "2026-12-03T00:00:00Z",
        workspaces: [
          { id: "ws-ht", feeder_id: "fdr-1", network_type: "HT", created_at: "2026-12-03T00:00:00Z" },
          { id: "ws-lt", feeder_id: "fdr-1", network_type: "LT", created_at: "2026-12-03T00:00:00Z" },
        ],
      },
    })],
    ["POST http://127.0.0.1:8000/api/v1/substations", () => ({
      status: 201,
      body: { id: "sub-1", name: "Rahuri", code: "RHR", created_at: "2026-12-03T00:00:00Z" },
    })],
    ["POST http://127.0.0.1:8000/api/v1/workspaces/ws-ht/surveys", () => ({
      status: 201,
      body: { id: "srv-1", workspace_id: "ws-ht", name: "HT Survey 01", source_folder: null, status: "created", created_at: "2026-12-03T00:00:00Z" },
    })],
    ["POST http://127.0.0.1:8000/api/v1/surveys/srv-1/input-folder", () => ({
      status: 200,
      body: { id: "srv-1", workspace_id: "ws-ht", name: "HT Survey 01", source_folder: "D:\\Survey", status: "created", created_at: "2026-12-03T00:00:00Z" },
    })],
    ["POST http://127.0.0.1:8000/api/v1/surveys/srv-1/scan", () => ({
      status: 200,
      body: { source_folder: "D:\\Survey", status: "valid", summary: { total_videos: 2, total_srts: 2, matched_pairs: 2, missing_srt: 0, missing_video: 0, duplicate_groups: 0, empty_files: 0, unknown_timestamps: 0, ignored_files: 0, total_video_size_mb: 120 }, pairs: [], issues: { missing_srt: [], missing_video: [], duplicates: [], empty_files: [], unknown_timestamps: [] }, ignored_files: [] },
    })],
    ["POST http://127.0.0.1:8000/api/v1/surveys/srv-1/process", () => ({
      status: 202,
      body: { id: "job-1", survey_run_id: "srv-1", mode: "prepare_only", status: "pending", device: "cpu", sample_interval: 1, current_stage: null, progress_percent: 0, cancel_requested: false, error_message: null, started_at: null, completed_at: null, created_at: "2026-12-03T00:00:00Z", stages: [] },
    })],
    ["GET http://127.0.0.1:8000/api/v1/jobs/job-1", () => ({
      status: 200,
      body: { id: "job-1", survey_run_id: "srv-1", mode: "full", status: "blocked", device: "cpu", sample_interval: 1, current_stage: "model_availability_check", progress_percent: 50, cancel_requested: false, error_message: "Missing required models", started_at: null, completed_at: null, created_at: "2026-12-03T00:00:00Z", stages: [] },
    })],
    ["GET http://127.0.0.1:8000/api/v1/models/availability", () => ({
      status: 200,
      body: { config_path: "configs/models.yaml", config_valid: true, config_error: null, resolved_device: "cpu", inference_ready: false, required_missing: ["pole_detector", "pole_classifier"], models: {} },
    })],
    ["GET http://127.0.0.1:8000/api/v1/surveys/srv-1/sessions/session_001/telemetry", () => ({
      status: 200,
      body: { session_id: "session_001", page: 1, page_size: 25, total: 100, total_pages: 4, items: [] },
    })],
    ["GET http://127.0.0.1:8000/api/v1/surveys/srv-1/assets", () => ({ status: 200, body: [] })],
    ["POST http://127.0.0.1:8000/api/v1/assets/asset-1/review", () => ({
      status: 200,
      body: { review_id: "rev-1", physical_asset_id: "asset-1", decision: "corrected", created_at: "2026-12-03T00:00:00Z" },
    })],
    ["GET http://127.0.0.1:8000/api/v1/surveys/srv-1/excel-preview", () => ({
      status: 200,
      body: { survey_run_id: "srv-1", workbook_exists: true, workbook_size_bytes: 2048, sheets: ["Asset Inventory"], columns: [], total_rows: 1, review_required_rows: 0, rows: [] },
    })],
    ["POST http://127.0.0.1:8000/api/v1/surveys/srv-1/exports/regenerate", () => ({
      status: 200,
      body: { survey_run_id: "srv-1", regenerated: true, exports: { xlsx: "asset_inventory.xlsx" } },
    })],
  ]);

  try {
    const { surveyService } = await import("../services/survey-service.ts");
    const { processingService } = await import("../services/processing-service.ts");
    const { modelService } = await import("../services/model-service.ts");
    const { assetService } = await import("../services/asset-service.ts");
    const { exportService } = await import("../services/export-service.ts");

    const dash = await surveyService.getDashboard();
    assert.equal(dash.counts.substations, 1);
    assert.equal(dash.system.model_inference_ready, false);

    const sub = await surveyService.createSubstation({ name: "Rahuri", code: "RHR" });
    assert.equal(sub.id, "sub-1");

    const feeder = await surveyService.createFeeder(sub.id, { name: "Feeder 01", code: "F01" });
    assert.equal(feeder.workspaces.length, 2);

    const survey = await surveyService.createSurveyRun("ws-ht", { name: "HT Survey 01" });
    assert.equal(survey.id, "srv-1");

    await processingService.registerInputFolder(survey.id, "D:\\Survey");
    const scan = await processingService.scanInputFolder(survey.id);
    assert.equal(scan.summary.matched_pairs, 2);

    const job = await processingService.startProcessing(survey.id, {
      prepare_only: true,
      device: "cpu",
      sample_interval: 1,
      logical_merge_only: false,
    });
    assert.equal(job.id, "job-1");

    const jobState = await processingService.getJob("job-1");
    assert.equal(jobState.status, "blocked");

    const avail = await modelService.checkAvailability("cpu");
    assert.equal(avail.inference_ready, false);

    const liveStatus = await (async () => {
      assert.ok(processingService.getLiveInferenceFrameUrl(survey.id, 3).includes("frame?seq=3"));
      return typeof processingService.getLiveInferenceStatus;
    })();
    assert.equal(liveStatus, "function");
    assert.equal(typeof modelService.testInferSingleImage, "function");

    const tele = await processingService.getSessionTelemetry(survey.id, "session_001", { page: 1, page_size: 25 });
    assert.equal(tele.total_pages, 4);

    const assets = await assetService.listSurveyAssets(survey.id);
    assert.equal(assets.length, 0);

    const rev = await assetService.submitReview("asset-1", {
      reviewer: "eng_1",
      decision: "corrected",
      reviewed_class: "33kv_pole",
    });
    assert.equal(rev.decision, "corrected");

    const preview = await exportService.getExcelPreview(survey.id);
    assert.equal(preview.workbook_exists, true);
    const regen = await exportService.regenerateExports(survey.id);
    assert.equal(regen.regenerated, true);
    assert.ok(exportService.getDownloadUrl(survey.id, "xlsx").endsWith("/exports/xlsx/download"));
    assert.ok(
      exportService.getDownloadUrl(survey.id, "annotated_video").endsWith("/exports/annotated_video/download")
    );
    assert.ok(
      processingService.getPartialAnnotatedVideoDownloadUrl(survey.id).endsWith("/annotated-video/partial/download")
    );
    assert.ok(
      processingService.getAnnotatedVideoStreamUrl(survey.id, true).includes("partial=true")
    );
  } finally {
    globalThis.fetch = origFetch;
  }
});

test("Hydration-safe stores match SSR server snapshots and preserve persisted survey and sidebar state", async () => {
  const backing = new Map();
  const listeners = new Map();
  const origWindow = globalThis.window;

  const mockStorage = {
    getItem(key) {
      return backing.has(key) ? backing.get(key) : null;
    },
    setItem(key, value) {
      backing.set(key, String(value));
    },
    removeItem(key) {
      backing.delete(key);
    },
  };

  try {
    globalThis.window = {
      localStorage: mockStorage,
      addEventListener(type, fn) {
        if (!listeners.has(type)) listeners.set(type, new Set());
        listeners.get(type).add(fn);
      },
      removeEventListener(type, fn) {
        listeners.get(type)?.delete(fn);
      },
    };

    const {
      SURVEY_CONTEXT_STORAGE_KEY,
      SIDEBAR_COLLAPSED_STORAGE_KEY,
      EMPTY_SURVEY_CONTEXT,
      normalizeSurveyContext,
      createLocalStorageStore,
    } = await import("../lib/storage.ts");

    // Pre-populate storage as if the user refreshed the page with an active survey & collapsed sidebar
    const savedContext = {
      substationId: "sub-1",
      substationName: "Rahuri 33/11kV",
      feederId: "fdr-1",
      feederName: "Feeder 01",
      workspaceId: "ws-ht",
      networkType: "HT",
      surveyId: "srv-42",
      surveyName: "Monsoon Inspection",
    };
    backing.set(SURVEY_CONTEXT_STORAGE_KEY, JSON.stringify(savedContext));
    backing.set(SIDEBAR_COLLAPSED_STORAGE_KEY, "true");

    const surveyStore = createLocalStorageStore(
      SURVEY_CONTEXT_STORAGE_KEY,
      EMPTY_SURVEY_CONTEXT,
      (raw) => (raw ? normalizeSurveyContext(JSON.parse(raw)) : EMPTY_SURVEY_CONTEXT)
    );
    const sidebarStore = createLocalStorageStore(
      SIDEBAR_COLLAPSED_STORAGE_KEY,
      false,
      (raw, fb) => (raw === "true" ? true : raw === "false" ? false : fb)
    );

    // Server / initial hydration snapshots must stay empty/default even with storage populated
    assert.deepEqual(surveyStore.getServerSnapshot(), {});
    assert.equal(sidebarStore.getServerSnapshot(), false);

    // Creating/subscribing does NOT overwrite persisted localStorage with empty initial state
    const unsub = surveyStore.subscribe(() => {});
    assert.deepEqual(JSON.parse(backing.get(SURVEY_CONTEXT_STORAGE_KEY)), savedContext);
    assert.equal(backing.get(SIDEBAR_COLLAPSED_STORAGE_KEY), "true");

    // Client snapshot restores the exact saved context and maintains referential stability
    const clientSnap1 = surveyStore.getSnapshot();
    const clientSnap2 = surveyStore.getSnapshot();
    assert.strictEqual(clientSnap1, clientSnap2);
    assert.deepEqual(clientSnap1, savedContext);
    assert.equal(sidebarStore.getSnapshot(), true);

    // Updating & clearing updates storage safely
    sidebarStore.setValue(false);
    assert.equal(sidebarStore.getSnapshot(), false);
    assert.equal(backing.get(SIDEBAR_COLLAPSED_STORAGE_KEY), "false");

    surveyStore.clearValue();
    assert.deepEqual(surveyStore.getSnapshot(), {});
    assert.equal(backing.has(SURVEY_CONTEXT_STORAGE_KEY), false);

    // Malformed storage payload falls back cleanly
    backing.set(SURVEY_CONTEXT_STORAGE_KEY, "{broken json");
    const corruptStore = createLocalStorageStore(
      SURVEY_CONTEXT_STORAGE_KEY,
      EMPTY_SURVEY_CONTEXT,
      (raw) => {
        if (!raw) return EMPTY_SURVEY_CONTEXT;
        try {
          return normalizeSurveyContext(JSON.parse(raw));
        } catch {
          return EMPTY_SURVEY_CONTEXT;
        }
      }
    );
    assert.deepEqual(corruptStore.getSnapshot(), {});

    unsub();
  } finally {
    if (origWindow === undefined) {
      delete globalThis.window;
    } else {
      globalThis.window = origWindow;
    }
  }
});

test("Detection confidence threshold UI bounds, helper text, monitor metrics, and payload propagation", async () => {
  const cfgSrc = fs.readFileSync(
    path.join(FRONTEND_ROOT, "components/processing/ProcessingConfigPanel.tsx"),
    "utf8"
  );
  assert.ok(cfgSrc.includes("Detection Confidence Threshold"));
  assert.ok(cfgSrc.includes("min={0.25}"));
  assert.ok(cfgSrc.includes("max={0.95}"));
  assert.ok(cfgSrc.includes('step="0.05"'));
  assert.ok(cfgSrc.includes("Higher confidence thresholds reduce weak detections but may also miss genuine electrical poles."));

  const monSrc = fs.readFileSync(
    path.join(FRONTEND_ROOT, "components/processing/ProcessingMonitorPanel.tsx"),
    "utf8"
  );
  assert.ok(monSrc.includes("Detection Filtering vs Physical Asset Counts"));
  assert.ok(monSrc.includes("Filtered Low-Conf"));
  assert.ok(monSrc.includes("Unsupported Classes"));
  assert.ok(monSrc.includes("Final Pole Candidates"));

  const { processingService } = await import("../services/processing-service.ts");
  const origFetch = globalThis.fetch;
  let sentPayload = null;
  globalThis.fetch = createMockFetch([
    [
      "POST http://127.0.0.1:8000/api/v1/surveys/run-1/process",
      (_url, opts) => {
        sentPayload = JSON.parse(opts.body);
        return {
          status: 200,
          body: {
            id: "job-1",
            survey_run_id: "run-1",
            mode: "full",
            status: "pending",
            device: "cpu",
            sample_interval: 1,
            config_json: JSON.stringify(sentPayload),
            current_stage: null,
            progress_percent: 0,
            cancel_requested: false,
            error_message: null,
            started_at: null,
            completed_at: null,
            created_at: "2026-12-07T00:00:00Z",
            stages: [],
          },
        };
      },
    ],
  ]);
  try {
    await processingService.startProcessing("run-1", {
      mode: "full",
      prepare_only: false,
      device: "cpu",
      logical_merge_only: false,
      detection_confidence_threshold: 0.6,
      detection_candidate_collection_threshold: 0.25,
      detection_filtering_mode: "two_stage_collect",
      tracker_allow_low_confidence_new_tracks: false,
    });
    assert.equal(sentPayload.detection_confidence_threshold, 0.6);
    assert.equal(sentPayload.detection_filtering_mode, "two_stage_collect");
    assert.equal(sentPayload.tracker_allow_low_confidence_new_tracks, false);
  } finally {
    globalThis.fetch = origFetch;
  }
});

test("Geotagged pole image input mode UI components and API services integrate cleanly", async () => {
  const inputSrc = fs.readFileSync(
    path.join(FRONTEND_ROOT, "components/input/InputValidationPanel.tsx"),
    "utf8"
  );
  assert.ok(inputSrc.includes("Geotagged Image Processing"));
  assert.ok(inputSrc.includes("Image Input Validation Summary"));
  assert.ok(inputSrc.includes("individual_pole_images"));
  assert.ok(inputSrc.includes("original_scene_images"));

  const cfgSrc = fs.readFileSync(
    path.join(FRONTEND_ROOT, "components/processing/ProcessingConfigPanel.tsx"),
    "utf8"
  );
  assert.ok(cfgSrc.includes("Geotagged Image Processing Configuration"));
  assert.ok(cfgSrc.includes("Extract EXIF / DJI XMP GPS"));
  assert.ok(cfgSrc.includes("Check Exact & Visual Duplicates"));

  const monSrc = fs.readFileSync(
    path.join(FRONTEND_ROOT, "components/processing/ProcessingMonitorPanel.tsx"),
    "utf8"
  );
  assert.ok(monSrc.includes("Geotagged Image Processing Monitor"));
  assert.ok(monSrc.includes("image_metadata_extraction"));
  assert.ok(monSrc.includes("image_duplicate_check"));

  const { surveyService } = await import("../services/survey-service.ts");
  const { processingService } = await import("../services/processing-service.ts");
  const origFetch = globalThis.fetch;
  let capturedSurvey = null;
  let capturedScanUrl = null;
  globalThis.fetch = createMockFetch([
    [
      "POST http://127.0.0.1:8000/api/v1/workspaces/ws-1/surveys",
      (_url, opts) => {
        capturedSurvey = JSON.parse(opts.body);
        return {
          status: 201,
          body: {
            id: "srv-img-1",
            workspace_id: "ws-1",
            name: capturedSurvey.name,
            source_folder: null,
            input_type: capturedSurvey.input_type,
            image_processing_mode: capturedSurvey.image_processing_mode,
            recursive_scan: capturedSurvey.recursive_scan,
            status: "created",
            created_at: "2026-12-07T00:00:00Z",
          },
        };
      },
    ],
    [
      "POST http://127.0.0.1:8000/api/v1/surveys/srv-img-1/scan",
      (url) => {
        capturedScanUrl = String(url);
        return {
          status: 200,
          body: {
            input_type: "geotagged_images",
            status: "ready",
            summary: { valid_images: 2, images_with_gps: 2 },
            images: [],
            ignored_files: [],
          },
        };
      },
    ],
  ]);
  try {
    await surveyService.createSurveyRun("ws-1", {
      name: "Img Survey",
      input_type: "geotagged_images",
      image_processing_mode: "individual_pole_images",
      recursive_scan: true,
    });
    assert.equal(capturedSurvey.input_type, "geotagged_images");
    assert.equal(capturedSurvey.image_processing_mode, "individual_pole_images");
    await processingService.scanInputFolder("srv-img-1", {
      recursive: true,
      image_processing_mode: "original_scene_images",
    });
    assert.ok(capturedScanUrl.includes("recursive=true"));
    assert.ok(capturedScanUrl.includes("image_processing_mode=original_scene_images"));
  } finally {
    globalThis.fetch = origFetch;
  }
});

test("Video playback speed controls support slow, normal (1x), and fast speeds in both annotated and merged players", () => {
  const speedControlSrc = fs.readFileSync(
    path.join(FRONTEND_ROOT, "components/video/PlaybackSpeedControl.tsx"),
    "utf8"
  );
  assert.ok(speedControlSrc.includes("[0.25, 0.5, 0.75, 1, 1.25, 1.5, 2]"));
  assert.ok(speedControlSrc.includes("defaultPlaybackRate = speed"));
  assert.ok(speedControlSrc.includes("playbackRate = speed"));

  for (const rel of [
    "components/video/AnnotatedInferenceVideoCard.tsx",
    "components/video/VideoTelemetryPanel.tsx",
  ]) {
    const src = fs.readFileSync(path.join(FRONTEND_ROOT, rel), "utf8");
    assert.ok(src.includes("PlaybackSpeedControl"), `${rel} missing PlaybackSpeedControl`);
    assert.ok(src.includes("applyVideoPlaybackSpeed"), `${rel} missing applyVideoPlaybackSpeed`);
    assert.ok(src.includes("onLoadedMetadata"), `${rel} missing onLoadedMetadata speed sync`);
    assert.ok(src.includes("onCanPlay"), `${rel} missing onCanPlay speed sync`);
    assert.ok(src.includes("onPlay"), `${rel} missing onPlay speed sync`);
    assert.ok(src.includes("onRateChange"), `${rel} missing onRateChange sync`);
  }
});

test("DJI Multi-View image workflow UI, grouping preview, and 4-view asset dossier integrate cleanly", () => {
  for (const rel of [
    "app/surveys/page.tsx",
    "components/input/InputValidationPanel.tsx",
    "components/processing/ProcessingConfigPanel.tsx",
  ]) {
    const src = fs.readFileSync(path.join(FRONTEND_ROOT, rel), "utf8");
    assert.ok(src.includes("multi_view_dji_images"), `${rel} missing multi_view_dji_images`);
    assert.ok(src.includes("DJI Multi-View Pole Images"), `${rel} missing display label`);
  }
  const inputSrc = fs.readFileSync(path.join(FRONTEND_ROOT, "components/input/InputValidationPanel.tsx"), "utf8");
  assert.ok(inputSrc.includes("previewMultiViewGrouping"));
  const monSrc = fs.readFileSync(path.join(FRONTEND_ROOT, "components/processing/ProcessingMonitorPanel.tsx"), "utf8");
  assert.ok(monSrc.includes("Proposed Groups"));
  assert.ok(monSrc.includes("Complete / Incomp"));
  const assetSrc = fs.readFileSync(path.join(FRONTEND_ROOT, "app/assets/[assetId]/page.tsx"), "utf8");
  assert.ok(assetSrc.includes("Front View (Supporting)"));
  assert.ok(assetSrc.includes("Top View (GPS Source)"));
  assert.ok(assetSrc.includes("Full View (Original Exported)"));
  assert.ok(assetSrc.includes("Internal Detection Crop"));
  assert.ok(assetSrc.includes("reviewed_top_view_image_path"));
});

test("Exports panel displays category-specific Sheet1 schema counts (81 / 107) without 115-column references", () => {
  const expSrc = fs.readFileSync(path.join(FRONTEND_ROOT, "components/exports/ExportsAndExcelPanel.tsx"), "utf8");
  assert.ok(!expSrc.includes("115"), "ExportsAndExcelPanel.tsx must not hardcode stale 115 column count");
  assert.ok(expSrc.includes("107"));
  assert.ok(expSrc.includes("81"));
  assert.ok(expSrc.includes("schema_column_counts_by_category"));
});

test("Multi-model annotated video & live inference UI expose category legend, model statuses, and genuine overlay sync", async () => {
  const { processingService } = await import("../services/processing-service.ts");
  assert.equal(
    processingService.getLiveInferenceFrameUrl("srv-mm", 7, true),
    "http://127.0.0.1:8000/api/v1/surveys/srv-mm/live-inference/frame?seq=7&raw=true"
  );

  const origFetch = globalThis.fetch;
  globalThis.fetch = createMockFetch([
    [
      "GET http://127.0.0.1:8000/api/v1/surveys/srv-mm/annotated-video/overlays",
      () => ({
        status: 200,
        body: {
          survey_run_id: "srv-mm",
          is_finalized: true,
          width: 1280,
          height: 720,
          encoder_fps: 2,
          preserves_source_duration: true,
          duration_seconds: 1.0,
          category_color_legend: [],
          model_statuses: {},
          frames: [],
        },
      }),
    ],
  ]);
  try {
    const ov = await processingService.getAnnotatedVideoOverlays("srv-mm");
    assert.equal(ov.is_finalized, true);
    assert.equal(ov.width, 1280);
  } finally {
    globalThis.fetch = origFetch;
  }

  const sharedSrc = fs.readFileSync(
    path.join(FRONTEND_ROOT, "components/video/MultiModelAnnotationShared.tsx"),
    "utf8"
  );
  for (const token of ["#22c55e", "#f5cd08", "#3b82f6", "#a855f7", "#a0a0a0", "CategoryColorLegend", "ModelStatusesStrip", "AnnotationLayerToggles"]) {
    assert.ok(sharedSrc.includes(token), `MultiModelAnnotationShared.tsx missing ${token}`);
  }

  const liveSrc = fs.readFileSync(
    path.join(FRONTEND_ROOT, "components/processing/LiveInferencePanel.tsx"),
    "utf8"
  );
  assert.ok(liveSrc.includes("Interactive Vector Overlays"));
  assert.ok(liveSrc.includes("Live Preliminary Predictions"));
  assert.ok(liveSrc.includes("AnnotationLayerToggles"));

  const videoSrc = fs.readFileSync(
    path.join(FRONTEND_ROOT, "components/video/AnnotatedInferenceVideoCard.tsx"),
    "utf8"
  );
  assert.ok(videoSrc.includes("getAnnotatedVideoOverlays"));
  assert.ok(videoSrc.includes("onTimeUpdate"));
  assert.ok(videoSrc.includes("onSeeked"));
  assert.ok(videoSrc.includes("Finalized Multi-Model Video"));
});

test("Original Merged Video tab navigation and merged video download controls are wired end-to-end", async () => {
  const { processingService } = await import("../services/processing-service.ts");
  assert.equal(
    processingService.getMergedVideoDownloadUrl("srv-mv"),
    "http://127.0.0.1:8000/api/v1/surveys/srv-mv/merged-video/download"
  );
  assert.equal(
    processingService.getMergedVideoDownloadUrl("srv-mv", "session_001"),
    "http://127.0.0.1:8000/api/v1/surveys/srv-mv/merged-video/download?session_id=session_001"
  );

  const surveyPageSrc = fs.readFileSync(
    path.join(FRONTEND_ROOT, "app/surveys/[surveyId]/page.tsx"),
    "utf8"
  );
  assert.ok(surveyPageSrc.includes("useRouter"));
  assert.ok(surveyPageSrc.includes("usePathname"));
  assert.ok(surveyPageSrc.includes("handleSelectTab"));
  assert.ok(surveyPageSrc.includes("onNavigateTab={(tab) => handleSelectTab(tab as TabId)}"));

  const monSrc = fs.readFileSync(
    path.join(FRONTEND_ROOT, "components/processing/ProcessingMonitorPanel.tsx"),
    "utf8"
  );
  assert.ok(monSrc.includes("onNavigateTab={onNavigateTab}"));

  const liveSrc = fs.readFileSync(
    path.join(FRONTEND_ROOT, "components/processing/LiveInferencePanel.tsx"),
    "utf8"
  );
  assert.ok(liveSrc.includes("onNavigateTab"));
  assert.ok(liveSrc.includes('onNavigateTab("video")'));
  assert.ok(liveSrc.includes("Original Merged Video"));
  assert.ok(liveSrc.includes("getMergedVideoDownloadUrl"));
  assert.ok(liveSrc.includes("Download Merged Video"));

  const cardSrc = fs.readFileSync(
    path.join(FRONTEND_ROOT, "components/video/AnnotatedInferenceVideoCard.tsx"),
    "utf8"
  );
  assert.ok(cardSrc.includes("getMergedVideoDownloadUrl"));
  assert.ok(cardSrc.includes("Download Merged Video"));

  const vtpSrc = fs.readFileSync(
    path.join(FRONTEND_ROOT, "components/video/VideoTelemetryPanel.tsx"),
    "utf8"
  );
  assert.ok(vtpSrc.includes("merged_video_downloadable"));
});
