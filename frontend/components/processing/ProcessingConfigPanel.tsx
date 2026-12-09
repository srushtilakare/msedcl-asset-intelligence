"use client";

import React, { useEffect, useState } from "react";
import { ChevronDown, ChevronUp, Cpu, Play, RotateCcw } from "lucide-react";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { modelService } from "@/services/model-service";
import { processingService } from "@/services/processing-service";
import type {
  ImageProcessingMode,
  InputType,
  ProcessSurveyPayload,
  SamplingEstimateResponse,
} from "@/types";

const TARGET_FPS_OPTIONS: Array<{ label: string; value: number; mode: "fixed_fps" | "all_frames" }> = [
  { label: "0.5 FPS (1 frame / 2s)", value: 0.5, mode: "fixed_fps" },
  { label: "1 FPS", value: 1, mode: "fixed_fps" },
  { label: "2 FPS (Recommended CPU)", value: 2, mode: "fixed_fps" },
  { label: "3 FPS", value: 3, mode: "fixed_fps" },
  { label: "5 FPS", value: 5, mode: "fixed_fps" },
  { label: "10 FPS", value: 10, mode: "fixed_fps" },
  { label: "All frames (Source FPS)", value: 0, mode: "all_frames" },
];

const FALLBACK_DEFAULTS: ProcessSurveyPayload = {
  mode: "full",
  prepare_only: false,
  device: "cpu",
  sample_interval: 1,
  target_sampling_fps: 2,
  sampling_mode: "fixed_fps",
  adaptive_boost_fps: 5,
  detection_runtime: "auto",
  annotated_video_resolution: "720p",
  annotated_video_mode: "sampled_inference",
  annotated_video_timing_mode: "source_duration",
  annotated_video_segment_frames: 10,
  logical_merge_only: false,
  detection_confidence_threshold: 0.5,
  detection_strong_confidence_threshold: 0.7,
  detection_candidate_collection_threshold: 0.25,
  detection_filtering_mode: "two_stage_collect",
  classification_confidence_threshold: 0.6,
  tracker_low_conf_threshold: 0.35,
  tracker_allow_low_confidence_new_tracks: false,
  detection_image_size: 1280,
  crop_padding: 0.05,
  max_duration_seconds: null,
  max_frames: null,
  live_preview_interval_ms: 500,
  session_max_temporal_gap_seconds: 120,
  session_max_spatial_gap_meters: 500,
  video_merge_fallback_strategy: "fail",
  sync_tolerance_ms: 50,
  gps_neighbourhood_frames: 6,
  gps_cluster_radius_meters: 5,
  top_view_min_suitability_score: 0.45,
  tracker_max_age_frames: 30,
  tracker_iou_threshold: 0.3,
  tracklet_association_enabled: true,
  asset_grouping_auto_merge_enabled: true,
  candidate_verification_enabled: true,
  accuracy_profile: "balanced",
  enable_optional_attributes: true,
};

export function ProcessingConfigPanel({
  surveyId,
  disabled,
  modelInferenceReady,
  detectOnlyReady,
  inputType,
  imageProcessingMode,
  recursiveScan,
  onStart,
}: {
  surveyId?: string;
  disabled?: boolean;
  modelInferenceReady?: boolean;
  detectOnlyReady?: boolean;
  inputType?: InputType;
  imageProcessingMode?: ImageProcessingMode | null;
  recursiveScan?: boolean;
  onStart: (payload: ProcessSurveyPayload) => void;
}) {
  const isImageWorkflow = inputType === "geotagged_images";
  const [defaults, setDefaults] = useState<ProcessSurveyPayload>(FALLBACK_DEFAULTS);
  const [config, setConfig] = useState<ProcessSurveyPayload>({
    ...FALLBACK_DEFAULTS,
    input_type: inputType || "video_srt",
    image_processing_mode: imageProcessingMode || "individual_pole_images",
    recursive_scan: recursiveScan ?? true,
    image_gps_extraction_enabled: true,
    image_duplicate_check_enabled: true,
    image_verification_enabled: true,
    image_detection_enabled:
      (imageProcessingMode || "individual_pole_images") === "original_scene_images" ||
      (imageProcessingMode || "individual_pole_images") === "multi_view_dji_images",
    image_batch_size: 8,
    image_enhancement_enabled: false,
    dji_top_view_pitch_min: -90.5,
    dji_top_view_pitch_max: -85.0,
    dji_min_group_association_score: 0.45,
    dji_grouping_preview_only: false,
  });
  const [estimate, setEstimate] = useState<SamplingEstimateResponse | null>(null);
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [validationError, setValidationError] = useState<string | null>(null);

  useEffect(() => {
    modelService
      .getSettings()
      .then((res) => {
        const rc = res.runtime_configurable;
        const loaded: ProcessSurveyPayload = {
          ...FALLBACK_DEFAULTS,
          device: rc.inference_device || "cpu",
          sample_interval: rc.frame_sample_interval || 1,
          target_sampling_fps: rc.default_target_sampling_fps ?? 2,
          sampling_mode: rc.default_sampling_mode ?? "fixed_fps",
          detection_runtime: rc.default_detection_runtime ?? "auto",
          annotated_video_resolution: rc.annotated_video_resolution ?? "720p",
          annotated_video_timing_mode: rc.annotated_video_timing_mode ?? "source_duration",
          logical_merge_only: Boolean(rc.logical_merge_only),
          detection_confidence_threshold: rc.detection_confidence_threshold ?? 0.5,
          detection_strong_confidence_threshold: rc.detection_strong_confidence_threshold ?? 0.7,
          detection_candidate_collection_threshold: rc.detection_candidate_collection_threshold ?? 0.25,
          detection_filtering_mode: rc.detection_filtering_mode ?? "two_stage_collect",
          tracker_low_conf_threshold: rc.tracker_existing_track_support_threshold ?? 0.35,
          tracker_allow_low_confidence_new_tracks: rc.tracker_allow_low_confidence_new_tracks ?? false,
          accuracy_profile: rc.accuracy_profile ?? "balanced",
          tracklet_association_enabled: rc.tracklet_association_enabled ?? true,
          asset_grouping_auto_merge_enabled: rc.asset_grouping_auto_merge_enabled ?? true,
          classification_confidence_threshold: rc.classification_min_confidence ?? 0.6,
          session_max_temporal_gap_seconds: rc.session_max_temporal_gap_seconds ?? 120,
          session_max_spatial_gap_meters: rc.session_max_spatial_gap_meters ?? 500,
          video_merge_fallback_strategy: rc.video_merge_fallback_strategy || "fail",
          sync_tolerance_ms: rc.sync_tolerance_ms ?? 50,
          gps_neighbourhood_frames: rc.gps_neighbourhood_frames ?? 6,
          gps_cluster_radius_meters: rc.gps_cluster_radius_meters ?? 5,
          top_view_min_suitability_score: rc.top_view_min_suitability_score ?? 0.45,
          enable_optional_attributes: rc.enable_optional_attributes ?? true,
        };
        setDefaults(loaded);
        setConfig((prev) => ({
          ...loaded,
          input_type: prev.input_type || inputType || "video_srt",
          image_processing_mode: imageProcessingMode || prev.image_processing_mode || "individual_pole_images",
          recursive_scan: recursiveScan ?? prev.recursive_scan ?? true,
          image_gps_extraction_enabled: prev.image_gps_extraction_enabled ?? true,
          image_duplicate_check_enabled: prev.image_duplicate_check_enabled ?? true,
          image_verification_enabled: prev.image_verification_enabled ?? true,
          image_detection_enabled:
            (imageProcessingMode || prev.image_processing_mode || "individual_pole_images") === "original_scene_images" ||
            (imageProcessingMode || prev.image_processing_mode || "individual_pole_images") === "multi_view_dji_images",
          image_batch_size: prev.image_batch_size ?? 8,
          image_enhancement_enabled: false,
        }));
      })
      .catch(() => {});
  }, [inputType, imageProcessingMode, recursiveScan]);

  useEffect(() => {
    if (!surveyId || isImageWorkflow) return;
    processingService
      .getSamplingEstimate(surveyId, {
        target_sampling_fps: config.target_sampling_fps,
        sampling_mode: config.sampling_mode,
        sample_interval: config.sample_interval,
        max_duration_seconds: config.max_duration_seconds,
        max_frames: config.max_frames,
      })
      .then(setEstimate)
      .catch(() => setEstimate(null));
  }, [
    surveyId,
    isImageWorkflow,
    config.target_sampling_fps,
    config.sampling_mode,
    config.sample_interval,
    config.max_duration_seconds,
    config.max_frames,
  ]);

  const triggerRun = (mode: "prepare_only" | "detect_only" | "full") => {
    const detConf = config.detection_confidence_threshold ?? 0.5;
    const clsConf = config.classification_confidence_threshold ?? 0.6;
    if (!Number.isFinite(detConf) || detConf < 0.25 || detConf > 0.95) {
      setValidationError("Detection confidence threshold must be between 25% (0.25) and 95% (0.95).");
      return;
    }
    if (!Number.isFinite(clsConf) || clsConf < 0 || clsConf > 1) {
      setValidationError("Classification confidence threshold must be between 0.0 and 1.0.");
      return;
    }
    setValidationError(null);
    onStart({
      ...config,
      ...(isImageWorkflow
        ? {
            input_type: "geotagged_images",
            image_processing_mode: config.image_processing_mode || "individual_pole_images",
            recursive_scan: config.recursive_scan ?? true,
          }
        : {}),
      mode,
      prepare_only: mode === "prepare_only",
    });
  };

  const applyCpuSmokePreset = () => {
    setConfig((prev) => ({
      ...prev,
      device: "cpu",
      sampling_mode: "fixed_fps",
      target_sampling_fps: 1,
      detection_image_size: 640,
      max_duration_seconds: 15,
      logical_merge_only: true,
    }));
    setShowAdvanced(true);
    setValidationError(null);
  };

  const applyStandardPreset = () => {
    setConfig((prev) => ({
      ...prev,
      device: "cpu",
      sampling_mode: "fixed_fps",
      target_sampling_fps: 2,
      detection_image_size: 960,
      max_duration_seconds: null,
      max_frames: null,
      accuracy_profile: "balanced",
      tracklet_association_enabled: true,
      asset_grouping_auto_merge_enabled: true,
      candidate_verification_enabled: true,
    }));
    setValidationError(null);
  };

  const applyHighCoveragePreset = () => {
    setConfig((prev) => ({
      ...prev,
      sampling_mode: "fixed_fps",
      target_sampling_fps: 5,
      detection_image_size: 1280,
      max_duration_seconds: null,
      max_frames: null,
      accuracy_profile: "experimental_accuracy_improvement",
      tracklet_association_enabled: true,
      asset_grouping_auto_merge_enabled: true,
      candidate_verification_enabled: true,
    }));
    setValidationError(null);
  };

  const selectedFpsKey =
    config.sampling_mode === "all_frames" ? 0 : (config.target_sampling_fps ?? 2);

  return (
    <Card>
      <CardHeader className="flex flex-row flex-wrap items-center justify-between gap-2">
        <div>
          <CardTitle className="text-base">
            {isImageWorkflow ? "Geotagged Image Processing Configuration" : "Processing Mode & Parameters"}
          </CardTitle>
          <CardDescription className="text-xs">
            {isImageWorkflow
              ? "Configure individual pole images (bypass RT-DETR), original scene detection, or DJI Multi-View Pole Images (automatic front/full/top association, crop classification, and top-view GPS extraction)."
              : "Choose Preparation Only (no AI weights), Detection Only (RT-DETR + Tracking + Crops + GPS), or Complete Automation (Full Classification & Excel/GIS)."}
          </CardDescription>
        </div>
        {!isImageWorkflow && (
        <div className="flex flex-wrap items-center gap-1.5">
          <Button type="button" size="xs" variant="outline" onClick={applyCpuSmokePreset} title="1 FPS, 640px, 15s cap — CPU smoke test only; does not prove full pole coverage.">
            <Cpu className="mr-1 h-3 w-3" /> Quick Test (1 FPS / 640px)
          </Button>
          <Button type="button" size="xs" variant="outline" onClick={applyStandardPreset} title="2 FPS, 960px — balanced default for routine survey testing.">
            Balanced (2 FPS / 960px)
          </Button>
          <Button type="button" size="xs" variant="outline" onClick={applyHighCoveragePreset} title="5 FPS, 1280px — higher coverage, slower on CPU.">
            Accuracy Priority (5 FPS / 1280px)
          </Button>
          <Button
            type="button"
            size="xs"
            variant="ghost"
            onClick={() => {
              setConfig(defaults);
              setValidationError(null);
            }}
          >
            <RotateCcw className="mr-1 h-3 w-3" /> Reset Defaults
          </Button>
        </div>
        )}
      </CardHeader>

      <CardContent className="space-y-4">
        {validationError && (
          <div className="rounded border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700">
            {validationError}
          </div>
        )}

        {isImageWorkflow ? (
          <div className="space-y-4">
            <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
              <div>
                <label className="mb-1 block text-xs font-medium">Image Mode</label>
                <select
                  value={config.image_processing_mode || "individual_pole_images"}
                  onChange={(e) => {
                    const m = e.target.value as ImageProcessingMode;
                    setConfig({
                      ...config,
                      image_processing_mode: m,
                      image_detection_enabled: m === "original_scene_images" || m === "multi_view_dji_images",
                    });
                  }}
                  className="w-full rounded-md border bg-background px-2.5 py-1.5 text-xs"
                >
                  <option value="individual_pole_images">Individual Pole Images (Default)</option>
                  <option value="original_scene_images">Original Scene Images (Detect Poles)</option>
                  <option value="multi_view_dji_images">DJI Multi-View Pole Images</option>
                </select>
              </div>
              <div>
                <label className="mb-1 block text-xs font-medium">Inference Device & Batch Size</label>
                <div className="flex gap-1.5">
                  <select
                    value={config.device}
                    onChange={(e) => setConfig({ ...config, device: e.target.value })}
                    className="w-1/2 rounded-md border bg-background px-2 py-1.5 text-xs"
                  >
                    <option value="cpu">CPU</option>
                    <option value="cuda">CUDA GPU</option>
                    <option value="auto">Auto</option>
                  </select>
                  <input
                    type="number"
                    min={1}
                    max={64}
                    value={config.image_batch_size ?? 8}
                    onChange={(e) => setConfig({ ...config, image_batch_size: Number(e.target.value) || 8 })}
                    title="Classification batch size"
                    className="w-1/2 rounded-md border bg-background px-2 py-1.5 text-xs"
                  />
                </div>
              </div>
              <div>
                <label className="mb-1 block text-xs font-medium">Classification Min Conf</label>
                <input
                  type="number"
                  step="0.05"
                  min={0}
                  max={1}
                  value={config.classification_confidence_threshold ?? 0.6}
                  onChange={(e) =>
                    setConfig({ ...config, classification_confidence_threshold: Number(e.target.value) })
                  }
                  className="w-full rounded-md border bg-background px-2.5 py-1.5 text-xs"
                />
              </div>
              {config.image_detection_enabled && (
                <div>
                  <label className="mb-1 block text-xs font-medium">Scene Detection Acceptance Conf</label>
                  <input
                    type="number"
                    step="0.05"
                    min={0.25}
                    max={0.95}
                    value={config.detection_confidence_threshold ?? 0.5}
                    onChange={(e) =>
                      setConfig({ ...config, detection_confidence_threshold: Number(e.target.value) })
                    }
                    className="w-full rounded-md border bg-background px-2.5 py-1.5 text-xs"
                  />
                </div>
              )}
            </div>
            <div className="flex flex-wrap gap-4 rounded-md border bg-muted/20 p-3 text-xs">
              <label className="inline-flex items-center gap-1.5">
                <input
                  type="checkbox"
                  checked={config.recursive_scan ?? true}
                  onChange={(e) => setConfig({ ...config, recursive_scan: e.target.checked })}
                />
                Recursive Subfolder Scan
              </label>
              <label className="inline-flex items-center gap-1.5">
                <input
                  type="checkbox"
                  checked={config.image_gps_extraction_enabled ?? true}
                  onChange={(e) => setConfig({ ...config, image_gps_extraction_enabled: e.target.checked })}
                />
                Extract EXIF / DJI XMP GPS
              </label>
              <label className="inline-flex items-center gap-1.5">
                <input
                  type="checkbox"
                  checked={config.image_duplicate_check_enabled ?? true}
                  onChange={(e) => setConfig({ ...config, image_duplicate_check_enabled: e.target.checked })}
                />
                Check Exact & Visual Duplicates
              </label>
              <label className="inline-flex items-center gap-1.5">
                <input
                  type="checkbox"
                  checked={config.image_verification_enabled ?? true}
                  onChange={(e) => setConfig({ ...config, image_verification_enabled: e.target.checked })}
                />
                Optional Verification Cues
              </label>
              <label className="inline-flex items-center gap-1.5">
                <input
                  type="checkbox"
                  checked={Boolean(config.image_enhancement_enabled)}
                  onChange={(e) => setConfig({ ...config, image_enhancement_enabled: e.target.checked })}
                />
                Optional Enhancement (Off by Default)
              </label>
              {config.image_processing_mode === "multi_view_dji_images" && (
                <label className="inline-flex items-center gap-1.5 font-medium text-sky-800 dark:text-sky-300">
                  <input
                    type="checkbox"
                    checked={Boolean(config.dji_grouping_preview_only)}
                    onChange={(e) => setConfig({ ...config, dji_grouping_preview_only: e.target.checked })}
                  />
                  Grouping Preview Only (Metadata Sorting Without AI)
                </label>
              )}
            </div>
            {config.image_processing_mode === "multi_view_dji_images" && (
              <div className="grid gap-3 rounded-md border bg-sky-50/30 p-3 text-xs sm:grid-cols-2 lg:grid-cols-4 dark:bg-sky-950/15">
                <div>
                  <label className="mb-1 block text-[11px] font-medium">Top-View Gimbal Pitch Max (deg)</label>
                  <input
                    type="number"
                    step="1"
                    min={-90}
                    max={-45}
                    value={config.dji_top_view_pitch_max ?? -85}
                    onChange={(e) => setConfig({ ...config, dji_top_view_pitch_max: Number(e.target.value) })}
                    className="w-full rounded border bg-background px-2 py-1 text-xs"
                  />
                </div>
                <div>
                  <label className="mb-1 block text-[11px] font-medium">Min Association Score</label>
                  <input
                    type="number"
                    step="0.05"
                    min={0.1}
                    max={0.95}
                    value={config.dji_min_group_association_score ?? 0.45}
                    onChange={(e) => setConfig({ ...config, dji_min_group_association_score: Number(e.target.value) })}
                    className="w-full rounded border bg-background px-2 py-1 text-xs"
                  />
                </div>
                <div>
                  <label className="mb-1 block text-[11px] font-medium">Max Time Window (s, optional)</label>
                  <input
                    type="number"
                    min={5}
                    max={600}
                    placeholder="Auto (adaptive)"
                    value={config.dji_association_max_time_gap_seconds ?? ""}
                    onChange={(e) =>
                      setConfig({
                        ...config,
                        dji_association_max_time_gap_seconds: e.target.value ? Number(e.target.value) : null,
                      })
                    }
                    className="w-full rounded border bg-background px-2 py-1 text-xs"
                  />
                </div>
                <div>
                  <label className="mb-1 block text-[11px] font-medium">Max Spatial Window (m, optional)</label>
                  <input
                    type="number"
                    min={5}
                    max={500}
                    placeholder="Auto (adaptive)"
                    value={config.dji_association_max_spatial_gap_meters ?? ""}
                    onChange={(e) =>
                      setConfig({
                        ...config,
                        dji_association_max_spatial_gap_meters: e.target.value ? Number(e.target.value) : null,
                      })
                    }
                    className="w-full rounded border bg-background px-2 py-1 text-xs"
                  />
                </div>
              </div>
            )}
          </div>
        ) : (
        <>

        {/* Basic Settings */}
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          <div>
            <label className="mb-1 block text-xs font-medium">Inference Device & Runtime</label>
            <div className="flex gap-1.5">
              <select
                value={config.device}
                onChange={(e) => setConfig({ ...config, device: e.target.value })}
                className="w-1/2 rounded-md border bg-background px-2 py-1.5 text-xs"
              >
                <option value="cpu">CPU</option>
                <option value="cuda">CUDA GPU</option>
                <option value="auto">Auto</option>
              </select>
              <select
                value={config.detection_runtime || "auto"}
                onChange={(e) =>
                  setConfig({
                    ...config,
                    detection_runtime: e.target.value as ProcessSurveyPayload["detection_runtime"],
                  })
                }
                className="w-1/2 rounded-md border bg-background px-2 py-1.5 text-xs"
                title="Detection inference runtime"
              >
                <option value="auto">Auto Runtime</option>
                <option value="pytorch">PyTorch CPU</option>
                <option value="onnxruntime">ONNX Runtime</option>
                <option value="openvino">OpenVINO CPU</option>
              </select>
            </div>
          </div>

          <div>
            <label className="mb-1 block text-xs font-medium">Target Sampling FPS</label>
            <select
              value={selectedFpsKey}
              onChange={(e) => {
                const val = Number(e.target.value);
                if (val <= 0) {
                  setConfig({ ...config, sampling_mode: "all_frames", target_sampling_fps: 0 });
                } else {
                  setConfig({
                    ...config,
                    sampling_mode:
                      config.sampling_mode === "adaptive_fps" ? "adaptive_fps" : "fixed_fps",
                    target_sampling_fps: val,
                  });
                }
              }}
              className="w-full rounded-md border bg-background px-2.5 py-1.5 text-xs"
            >
              {TARGET_FPS_OPTIONS.map((opt) => (
                <option key={opt.label} value={opt.value}>
                  {opt.label}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="mb-1 block text-xs font-medium">Detector Resolution / Video Out</label>
            <div className="flex gap-1.5">
              <select
                value={config.detection_image_size ?? 1280}
                onChange={(e) =>
                  setConfig({ ...config, detection_image_size: Number(e.target.value) })
                }
                className="w-1/2 rounded-md border bg-background px-2 py-1.5 text-xs"
                title="RT-DETR input resolution"
              >
                <option value={640}>640 px</option>
                <option value={960}>960 px</option>
                <option value={1280}>1280 px</option>
              </select>
              <select
                value={config.annotated_video_resolution || "720p"}
                onChange={(e) =>
                  setConfig({
                    ...config,
                    annotated_video_resolution: e.target.value as "720p" | "1080p" | "source",
                  })
                }
                className="w-1/2 rounded-md border bg-background px-2 py-1.5 text-xs"
                title="Annotated MP4 output resolution"
              >
                <option value="720p">720p MP4</option>
                <option value="1080p">1080p MP4</option>
                <option value="source">Source MP4</option>
              </select>
            </div>
          </div>

          <div>
            <label className="mb-1 block text-xs font-medium">
              Detection Confidence Threshold{" "}
              <span className="font-mono text-[11px] text-primary">
                ({Math.round((config.detection_confidence_threshold ?? 0.5) * 100)}% / {(config.detection_confidence_threshold ?? 0.5).toFixed(2)})
              </span>
            </label>
            <div className="flex gap-1.5">
              <input
                type="number"
                step="0.05"
                min={0.25}
                max={0.95}
                value={config.detection_confidence_threshold ?? 0.5}
                onChange={(e) =>
                  setConfig({ ...config, detection_confidence_threshold: Number(e.target.value) })
                }
                title="Normal detection inference / acceptance threshold (0.25–0.95, experimental default 0.50)"
                className="w-1/2 rounded-md border bg-background px-2 py-1.5 text-xs"
              />
              <input
                type="number"
                step="0.05"
                min={0}
                max={1}
                value={config.classification_confidence_threshold ?? 0.6}
                onChange={(e) =>
                  setConfig({
                    ...config,
                    classification_confidence_threshold: Number(e.target.value),
                  })
                }
                title="Classification confidence threshold"
                className="w-1/2 rounded-md border bg-background px-2 py-1.5 text-xs"
              />
            </div>
            <p className="mt-1 text-[10px] leading-tight text-muted-foreground">
              Higher confidence thresholds reduce weak detections but may also miss genuine electrical poles.
            </p>
          </div>
        </div>

        {/* Sampling Estimate & Adaptive Toggle */}
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-md border bg-muted/20 px-3 py-2 text-[11px]">
          <div className="flex flex-wrap items-center gap-3 font-mono">
            <span>
              Source FPS:{" "}
              <strong>{estimate ? `${estimate.source_video_fps}` : "—"}</strong>
            </span>
            <span>
              Target Sampling:{" "}
              <strong>
                {config.sampling_mode === "all_frames"
                  ? "All frames"
                  : `${config.target_sampling_fps ?? 2} FPS`}
              </strong>
            </span>
            <span>
              Est. Sampled Frames:{" "}
              <strong>
                {estimate && estimate.estimated_sampled_frames > 0
                  ? `${estimate.estimated_sampled_frames} / ${estimate.total_source_frames}`
                  : "Scan folder first"}
              </strong>
            </span>
            {estimate && estimate.total_duration_seconds > 0 && (
              <span>
                Source Duration: <strong>{estimate.total_duration_seconds.toFixed(1)}s</strong>
              </span>
            )}
          </div>
          {config.sampling_mode !== "all_frames" && (
            <label
              className="inline-flex items-center gap-1.5 text-[11px] text-muted-foreground"
              title="Experimental: boosts to 5 FPS around detected poles. May miss brief distant poles at low base FPS."
            >
              <input
                type="checkbox"
                checked={config.sampling_mode === "adaptive_fps"}
                onChange={(e) =>
                  setConfig({
                    ...config,
                    sampling_mode: e.target.checked ? "adaptive_fps" : "fixed_fps",
                  })
                }
              />
              Experimental Adaptive Sampling (5 FPS boost near poles)
            </label>
          )}
        </div>

        {/* Advanced Settings */}
        <div>
          <button
            type="button"
            onClick={() => setShowAdvanced((s) => !s)}
            className="inline-flex items-center gap-1 text-xs font-medium text-primary hover:underline"
          >
            {showAdvanced ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
            Advanced Inference, Crop & Telemetry Settings
          </button>

          {showAdvanced && (
            <div className="mt-3 grid gap-3 rounded-lg border bg-muted/20 p-3 sm:grid-cols-3 lg:grid-cols-4">
              <div>
                <label className="mb-1 block text-[11px] font-medium">Video Merging Mode</label>
                <select
                  value={config.logical_merge_only ? "logical" : "physical"}
                  onChange={(e) =>
                    setConfig({ ...config, logical_merge_only: e.target.value === "logical" })
                  }
                  className="w-full rounded border bg-background px-2 py-1 text-xs"
                >
                  <option value="physical">Physical Stream-Copy Merge</option>
                  <option value="logical">Logical Timeline Only</option>
                </select>
              </div>
              <div>
                <label className="mb-1 block text-[11px] font-medium">Annotated Video Timing</label>
                <select
                  value={config.annotated_video_timing_mode || "source_duration"}
                  onChange={(e) =>
                    setConfig({
                      ...config,
                      annotated_video_timing_mode: e.target.value as "source_duration" | "accelerated",
                    })
                  }
                  className="w-full rounded border bg-background px-2 py-1 text-xs"
                >
                  <option value="source_duration">Preserve Source Duration</option>
                  <option value="accelerated">Accelerated Sampled Playback</option>
                </select>
              </div>
              <div>
                <label className="mb-1 block text-[11px] font-medium">Crop Padding Ratio</label>
                <input
                  type="number"
                  min={0}
                  max={0.5}
                  step="0.01"
                  value={config.crop_padding ?? 0.05}
                  onChange={(e) =>
                    setConfig({ ...config, crop_padding: Number(e.target.value) })
                  }
                  className="w-full rounded border bg-background px-2 py-1 text-xs"
                />
              </div>
              <div>
                <label className="mb-1 block text-[11px] font-medium">Segment Cap (Seconds)</label>
                <input
                  type="number"
                  min={1}
                  placeholder="Full video"
                  value={config.max_duration_seconds ?? ""}
                  onChange={(e) =>
                    setConfig({
                      ...config,
                      max_duration_seconds: e.target.value ? Number(e.target.value) : null,
                    })
                  }
                  className="w-full rounded border bg-background px-2 py-1 text-xs"
                />
              </div>
              <div>
                <label className="mb-1 block text-[11px] font-medium">Max Frames Cap</label>
                <input
                  type="number"
                  min={1}
                  placeholder="Unlimited"
                  value={config.max_frames ?? ""}
                  onChange={(e) =>
                    setConfig({
                      ...config,
                      max_frames: e.target.value ? Number(e.target.value) : null,
                    })
                  }
                  className="w-full rounded border bg-background px-2 py-1 text-xs"
                />
              </div>
              <div>
                <label className="mb-1 block text-[11px] font-medium">Live Preview Interval (ms)</label>
                <input
                  type="number"
                  min={100}
                  max={10000}
                  step={100}
                  value={config.live_preview_interval_ms ?? 500}
                  onChange={(e) =>
                    setConfig({
                      ...config,
                      live_preview_interval_ms: Number(e.target.value) || 500,
                    })
                  }
                  className="w-full rounded border bg-background px-2 py-1 text-xs"
                />
              </div>
              <div>
                <label className="mb-1 block text-[11px] font-medium">Sync Tolerance (ms)</label>
                <input
                  type="number"
                  min={1}
                  value={config.sync_tolerance_ms ?? 50}
                  onChange={(e) =>
                    setConfig({ ...config, sync_tolerance_ms: Number(e.target.value) })
                  }
                  className="w-full rounded border bg-background px-2 py-1 text-xs"
                />
              </div>
              <div>
                <label className="mb-1 block text-[11px] font-medium">GPS Neighbourhood (±N)</label>
                <input
                  type="number"
                  min={1}
                  max={60}
                  value={config.gps_neighbourhood_frames ?? 6}
                  onChange={(e) =>
                    setConfig({ ...config, gps_neighbourhood_frames: Number(e.target.value) })
                  }
                  className="w-full rounded border bg-background px-2 py-1 text-xs"
                />
              </div>
              <div>
                <label className="mb-1 block text-[11px] font-medium">GPS Cluster Radius (m)</label>
                <input
                  type="number"
                  min={0.5}
                  step="0.5"
                  value={config.gps_cluster_radius_meters ?? 5}
                  onChange={(e) =>
                    setConfig({ ...config, gps_cluster_radius_meters: Number(e.target.value) })
                  }
                  className="w-full rounded border bg-background px-2 py-1 text-xs"
                />
              </div>
              <div>
                <label className="mb-1 block text-[11px] font-medium">Top-View Min Score</label>
                <input
                  type="number"
                  min={0}
                  max={1}
                  step="0.05"
                  value={config.top_view_min_suitability_score ?? 0.45}
                  onChange={(e) =>
                    setConfig({
                      ...config,
                      top_view_min_suitability_score: Number(e.target.value),
                    })
                  }
                  className="w-full rounded border bg-background px-2 py-1 text-xs"
                />
              </div>
              <div>
                <label className="mb-1 block text-[11px] font-medium">Tracker Max Age / IoU</label>
                <div className="flex gap-1">
                  <input
                    type="number"
                    min={1}
                    value={config.tracker_max_age_frames ?? 30}
                    onChange={(e) =>
                      setConfig({ ...config, tracker_max_age_frames: Number(e.target.value) })
                    }
                    className="w-1/2 rounded border bg-background px-2 py-1 text-xs"
                  />
                  <input
                    type="number"
                    min={0.05}
                    max={0.95}
                    step="0.05"
                    value={config.tracker_iou_threshold ?? 0.3}
                    onChange={(e) =>
                      setConfig({ ...config, tracker_iou_threshold: Number(e.target.value) })
                    }
                    className="w-1/2 rounded border bg-background px-2 py-1 text-xs"
                  />
                </div>
              </div>
              <div className="flex items-end pb-1 sm:col-span-2">
                <label className="inline-flex items-center gap-2 text-xs">
                  <input
                    type="checkbox"
                    checked={Boolean(config.enable_optional_attributes)}
                    onChange={(e) =>
                      setConfig({ ...config, enable_optional_attributes: e.target.checked })
                    }
                  />
                  Run Available Optional Attribute Models (Material)
                </label>
              </div>
              <div>
                <label className="mb-1 block text-[11px] font-medium">Detection Filtering Mode</label>
                <select
                  value={config.detection_filtering_mode || "two_stage_collect"}
                  onChange={(e) =>
                    setConfig({
                      ...config,
                      detection_filtering_mode: e.target.value as "two_stage_collect" | "strict_inference",
                    })
                  }
                  className="w-full rounded border bg-background px-2 py-1 text-xs"
                >
                  <option value="two_stage_collect">Strategy B: Two-Stage (Collect 0.25 + Support &ge;0.35)</option>
                  <option value="strict_inference">Strategy A: Strict Inference Threshold Only</option>
                </select>
              </div>
              <div>
                <label className="mb-1 block text-[11px] font-medium">Strong Tier Min (Experimental)</label>
                <input
                  type="number"
                  min={0.5}
                  max={0.99}
                  step="0.05"
                  value={config.detection_strong_confidence_threshold ?? 0.7}
                  onChange={(e) =>
                    setConfig({ ...config, detection_strong_confidence_threshold: Number(e.target.value) })
                  }
                  className="w-full rounded border bg-background px-2 py-1 text-xs"
                />
              </div>
              <div>
                <label className="mb-1 block text-[11px] font-medium">Existing Track Support Min</label>
                <input
                  type="number"
                  min={0.25}
                  max={0.95}
                  step="0.05"
                  value={config.tracker_low_conf_threshold ?? 0.35}
                  onChange={(e) =>
                    setConfig({ ...config, tracker_low_conf_threshold: Number(e.target.value) })
                  }
                  className="w-full rounded border bg-background px-2 py-1 text-xs"
                />
              </div>
              <div>
                <label className="mb-1 block text-[11px] font-medium">
                  Enhancement Profile (Experimental)
                </label>
                <select
                  value={config.image_enhancement_profile || "disabled"}
                  onChange={(e) => {
                    const prof = e.target.value as "disabled" | "fast" | "balanced" | "quality_priority";
                    setConfig({
                      ...config,
                      image_enhancement_profile: prof,
                      image_enhancement_enabled: prof !== "disabled",
                      classification_input_policy: prof === "disabled" ? "original_only" : (config.classification_input_policy || "original_only"),
                    });
                  }}
                  className="w-full rounded border bg-background px-2 py-1 text-xs"
                >
                  <option value="disabled">Disabled (Original Only)</option>
                  <option value="fast">Fast</option>
                  <option value="balanced">Balanced</option>
                  <option value="quality_priority">Quality Priority</option>
                </select>
              </div>
              <div>
                <label className="mb-1 block text-[11px] font-medium">
                  Multi-Obs Classification (Experimental)
                </label>
                <select
                  value={config.classification_profile || "baseline"}
                  onChange={(e) => {
                    const cprof = e.target.value as "baseline" | "fast" | "balanced" | "accuracy_priority";
                    setConfig({
                      ...config,
                      classification_profile: cprof,
                      multi_observation_classification_enabled: cprof !== "baseline",
                    });
                  }}
                  className="w-full rounded border bg-background px-2 py-1 text-xs"
                >
                  <option value="baseline">Baseline (Single Primary Crop)</option>
                  <option value="fast">Fast (Up to 2 Views)</option>
                  <option value="balanced">Balanced (Up to 3 Diverse Views)</option>
                  <option value="accuracy_priority">Accuracy Priority (Up to 5 Views)</option>
                </select>
              </div>
              <div>
                <label className="mb-1 block text-[11px] font-medium">
                  Accuracy & Association Profile
                </label>
                <select
                  value={config.accuracy_profile || "baseline"}
                  onChange={(e) => {
                    const prof = e.target.value as "baseline" | "balanced" | "experimental_accuracy_improvement";
                    setConfig({
                      ...config,
                      accuracy_profile: prof,
                      tracklet_association_enabled: prof !== "baseline",
                      asset_grouping_auto_merge_enabled: prof !== "baseline",
                      candidate_verification_enabled: true,
                    });
                  }}
                  className="w-full rounded border bg-background px-2 py-1 text-xs"
                >
                  <option value="baseline">Baseline (Tracklet Off)</option>
                  <option value="balanced">Balanced (Tracklet On)</option>
                  <option value="experimental_accuracy_improvement">Experimental Accuracy Improvement</option>
                </select>
              </div>
              <div className="flex flex-col justify-end gap-1 pb-1 sm:col-span-2">
                <label className="inline-flex items-center gap-2 text-xs">
                  <input
                    type="checkbox"
                    checked={Boolean(config.tracklet_association_enabled)}
                    onChange={(e) =>
                      setConfig({ ...config, tracklet_association_enabled: e.target.checked })
                    }
                  />
                  Enable Fragmented Tracklet Association
                </label>
                <label className="inline-flex items-center gap-2 text-xs">
                  <input
                    type="checkbox"
                    checked={Boolean(config.asset_grouping_auto_merge_enabled)}
                    onChange={(e) =>
                      setConfig({ ...config, asset_grouping_auto_merge_enabled: e.target.checked })
                    }
                  />
                  Enable Conflict-Safe Auto-Merge (Experimental)
                </label>
              </div>
            </div>
          )}
        </div>
        </>
        )}

        {/* 3 Mode Trigger Actions */}
        <div className="flex flex-wrap items-center gap-2.5 pt-1">
          <Button
            type="button"
            size="sm"
            variant="outline"
            disabled={disabled}
            onClick={() => triggerRun("prepare_only")}
          >
            <Play className="mr-1.5 h-3.5 w-3.5" />
            Preparation Only
          </Button>
          <Button
            type="button"
            size="sm"
            variant={detectOnlyReady && !modelInferenceReady ? "default" : "outline"}
            disabled={disabled}
            onClick={() => triggerRun("detect_only")}
          >
            <Play className="mr-1.5 h-3.5 w-3.5" />
            Detection Only
          </Button>
          <Button
            type="button"
            size="sm"
            variant={modelInferenceReady ? "default" : "outline"}
            disabled={disabled}
            onClick={() => triggerRun("full")}
          >
            <Play className="mr-1.5 h-3.5 w-3.5" />
            Complete Automation
          </Button>
          {modelInferenceReady === false && (
            <span className="text-[11px] text-amber-700 dark:text-amber-300">
              {detectOnlyReady
                ? "Detection model ready, classification model unavailable — use Detection Only."
                : "Required ML weights missing — Complete Automation will block at model check."}
            </span>
          )}
        </div>
      </CardContent>
    </Card>
  );
}
