"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import Link from "next/link";
import {
  AlertTriangle,
  FileText,
  Play,
  RefreshCw,
  RotateCcw,
  Square,
  Terminal,
} from "lucide-react";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { StatusBadge } from "@/components/shared/StatusBadge";
import { EmptyState } from "@/components/shared/EmptyState";
import { ProcessingConfigPanel } from "./ProcessingConfigPanel";
import { LiveInferencePanel } from "./LiveInferencePanel";
import { processingService } from "@/services/processing-service";
import { modelService } from "@/services/model-service";
import type {
  ImageProcessingMode,
  InputType,
  ProcessingJob,
  ProcessSurveyPayload,
} from "@/types";

const STAGE_LABELS: Record<string, string> = {
  input_scan: "1. Input Scanning & Video-SRT Pairing",
  metadata_and_srt: "2. Video Metadata Extraction & DJI SRT Parsing",
  session_validation: "3. Recording Session Continuity Validation",
  video_merge: "4. Physical / Logical Video Merging",
  master_srt_and_sync: "5. Master SRT Generation & Frame Synchronization",
  model_availability_check: "6. Model Availability & Readiness Check",
  detection_and_tracking: "7. Frame Decoding, Pole Detection & Tracking",
  asset_association_and_views: "8. Physical Asset Deduplication & View Selection",
  geolocation_and_classification: "9. Geolocation, Classification & Attributes",
  export_inventory: "10. Persistence, Excel Workbook & GIS Export",
  image_input_scan: "1. Image Folder Scanning",
  image_validation: "2. Image Validation",
  image_metadata_extraction: "3. EXIF / XMP Metadata Extraction",
  image_quality_assessment: "4. Image Quality Assessment",
  image_duplicate_check: "5. Exact & Visual Duplicate Checking",
  image_detection_and_cropping: "6. Optional Detection & Cropping",
  image_classification: "7. Electrical Classification (ConvNeXt)",
  image_asset_creation: "8. Physical Asset Creation",
  image_export_generation: "9. Unified Excel, Image & GIS Export",
};

function formatDuration(start: string | null, end: string | null): string {
  if (!start) return "—";
  const s = new Date(start).getTime();
  const e = end ? new Date(end).getTime() : Date.now();
  const sec = Math.max(0, (e - s) / 1000);
  return `${sec.toFixed(1)}s`;
}

export function ProcessingMonitorPanel({
  surveyId,
  hasSourceFolder,
  inputType,
  imageProcessingMode,
  recursiveScan,
  onJobFinished,
  onNavigateTab,
}: {
  surveyId: string;
  hasSourceFolder: boolean;
  inputType?: InputType;
  imageProcessingMode?: ImageProcessingMode | null;
  recursiveScan?: boolean;
  onJobFinished?: () => void;
  onNavigateTab?: (tab: string) => void;
}) {
  const isImageWorkflow = inputType === "geotagged_images";
  const [jobs, setJobs] = useState<ProcessingJob[]>([]);
  const [activeJob, setActiveJob] = useState<ProcessingJob | null>(null);
  const [modelReady, setModelReady] = useState<boolean | undefined>(undefined);
  const [detectOnlyReady, setDetectOnlyReady] = useState<boolean | undefined>(undefined);
  const [missingModels, setMissingModels] = useState<string[]>([]);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [logsOpen, setLogsOpen] = useState(false);
  const [logs, setLogs] = useState<string[]>([]);
  const lastConfigRef = useRef<ProcessSurveyPayload>({
    prepare_only: false,
    device: "cpu",
    sample_interval: 1,
    logical_merge_only: false,
  });

  const loadJobs = useCallback(async () => {
    try {
      const list = await processingService.listSurveyJobs(surveyId);
      setJobs(list);
      if (list.length > 0) {
        setActiveJob(list[0]);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load processing jobs.");
    }
  }, [surveyId]);

  useEffect(() => {
    void Promise.resolve().then(() => loadJobs());
    modelService
      .checkAvailability("cpu")
      .then((m) => {
        setModelReady(m.inference_ready);
        setDetectOnlyReady(m.detect_only_ready);
        setMissingModels(m.required_missing);
      })
      .catch(() => {});
  }, [loadJobs]);

  const isRunning = activeJob?.status === "pending" || activeJob?.status === "running";

  // Lightweight polling while job is pending/running (never artificial progress!)
  useEffect(() => {
    if (!activeJob || !isRunning) return;
    let consecutiveFailures = 0;
    const timer = window.setInterval(async () => {
      try {
        const updated = await processingService.getJob(activeJob.id);
        consecutiveFailures = 0;
        setActiveJob(updated);
        if (updated.status !== "pending" && updated.status !== "running") {
          void loadJobs();
          onJobFinished?.();
        }
      } catch (err) {
        consecutiveFailures += 1;
        if (consecutiveFailures >= 2) {
          setError(
            err instanceof Error
              ? `Backend polling interrupted (${err.message}). Reconnecting or check backend status.`
              : "Backend connection interrupted while monitoring job."
          );
        }
      }
    }, 2500);
    return () => window.clearInterval(timer);
  }, [activeJob, isRunning, loadJobs, onJobFinished]);

  const handleStart = async (payload: ProcessSurveyPayload) => {
    if (!hasSourceFolder) {
      setError("Register and scan a drone survey input folder in Input Data first.");
      return;
    }
    lastConfigRef.current = payload;
    setSubmitting(true);
    setError(null);
    try {
      const job = await processingService.startProcessing(surveyId, payload);
      setActiveJob(job);
      await loadJobs();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to start processing job.");
    } finally {
      setSubmitting(false);
    }
  };

  const handleResumeOrRetry = async (kind: "resume" | "retry") => {
    setSubmitting(true);
    setError(null);
    try {
      const fn =
        kind === "resume"
          ? processingService.resumeProcessing
          : processingService.retryProcessing;
      const job = await fn(surveyId, lastConfigRef.current);
      setActiveJob(job);
      await loadJobs();
    } catch (err) {
      setError(err instanceof Error ? err.message : `Failed to ${kind} job.`);
    } finally {
      setSubmitting(false);
    }
  };

  const handleCancel = async () => {
    if (!activeJob) return;
    try {
      const updated = await processingService.cancelJob(activeJob.id);
      setActiveJob(updated);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to cancel job.");
    }
  };

  const handleViewLogs = async () => {
    if (!activeJob) return;
    try {
      const res = await processingService.getJobLogs(activeJob.id, 150);
      setLogs(res.lines);
      setLogsOpen(true);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load logs.");
    }
  };

  return (
    <div className="space-y-4">
      <ProcessingConfigPanel
        surveyId={surveyId}
        disabled={submitting || isRunning || !hasSourceFolder}
        modelInferenceReady={modelReady}
        detectOnlyReady={detectOnlyReady}
        inputType={inputType}
        imageProcessingMode={imageProcessingMode}
        recursiveScan={recursiveScan}
        onStart={handleStart}
      />

      {!hasSourceFolder && (
        <div className="rounded-md border border-amber-300 bg-amber-50 px-3 py-2 text-xs text-amber-900">
          No input folder registered for this survey run. Register a folder in the <strong>Input Data</strong> tab before starting processing.
        </div>
      )}

      {error && (
        <div className="rounded-md border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700">
          {error}
        </div>
      )}

      {!activeJob ? (
        <EmptyState
          icon={Play}
          title="No processing jobs executed yet"
          description="Select Mode A (Preparation Only) or Mode B (Complete Automation) above to start processing."
        />
      ) : (
        <Card>
          <CardHeader className="flex flex-row flex-wrap items-center justify-between gap-3">
            <div>
              <div className="flex items-center gap-2">
                <CardTitle className="text-base">
                  Job Monitor ({activeJob.mode === "prepare_only" ? "Preparation Only" : "Full Pipeline"})
                </CardTitle>
                <StatusBadge status={activeJob.status} />
              </div>
              <CardDescription className="mt-0.5 font-mono text-[11px]">
                {isImageWorkflow
                  ? `Job ID: ${activeJob.id} · Device: ${activeJob.device} · Mode: Image Pipeline · Progress: ${activeJob.progress_percent.toFixed(0)}%`
                  : `Job ID: ${activeJob.id} · Device: ${activeJob.device} · Sample: 1/${activeJob.sample_interval} · Progress: ${activeJob.progress_percent.toFixed(0)}%`}
              </CardDescription>
            </div>

            <div className="flex flex-wrap items-center gap-1.5">
              {isRunning && (
                <Button size="xs" variant="destructive" onClick={() => void handleCancel()}>
                  <Square className="mr-1 h-3 w-3" /> Cancel
                </Button>
              )}
              {!isRunning && (activeJob.status === "failed" || activeJob.status === "blocked") && (
                <>
                  <Button
                    size="xs"
                    variant="outline"
                    disabled={submitting}
                    onClick={() => void handleResumeOrRetry("resume")}
                  >
                    <Play className="mr-1 h-3 w-3" /> Resume
                  </Button>
                  <Button
                    size="xs"
                    variant="outline"
                    disabled={submitting}
                    onClick={() => void handleResumeOrRetry("retry")}
                  >
                    <RotateCcw className="mr-1 h-3 w-3" /> Retry Failed
                  </Button>
                </>
              )}
              <Button size="xs" variant="outline" onClick={() => void loadJobs()}>
                <RefreshCw className={`mr-1 h-3 w-3 ${isRunning ? "animate-spin" : ""}`} /> Refresh
              </Button>
              <Button size="xs" variant="outline" onClick={() => void handleViewLogs()}>
                <Terminal className="mr-1 h-3 w-3" /> View Logs
              </Button>
              {onNavigateTab && activeJob.status === "completed" && (
                <>
                  {!isImageWorkflow && (
                    <Button size="xs" variant="outline" onClick={() => onNavigateTab("video")}>
                      <FileText className="mr-1 h-3 w-3" /> Inspect Artifacts
                    </Button>
                  )}
                  <Button size="xs" variant="outline" onClick={() => onNavigateTab("assets")}>
                    <FileText className="mr-1 h-3 w-3" /> View Assets
                  </Button>
                  <Button size="xs" onClick={() => onNavigateTab("exports")}>
                    Final Excel & ZIP Exports
                  </Button>
                </>
              )}
            </div>
          </CardHeader>

          <CardContent className="space-y-4">
            {/* Real backend progress bar */}
            <div className="space-y-1">
              <div className="h-2 w-full overflow-hidden rounded-full bg-muted">
                <div
                  className={`h-full transition-all ${
                    activeJob.status === "failed"
                      ? "bg-red-600"
                      : activeJob.status === "blocked"
                        ? "bg-amber-500"
                        : activeJob.status === "completed"
                          ? "bg-emerald-600"
                          : "bg-blue-600"
                  }`}
                  style={{ width: `${Math.min(100, Math.max(0, activeJob.progress_percent))}%` }}
                />
              </div>
              {activeJob.current_stage && isRunning && (
                <div className="text-[11px] text-muted-foreground">
                  Currently executing:{" "}
                  <span className="font-medium text-foreground">
                    {STAGE_LABELS[activeJob.current_stage] || activeJob.current_stage}
                  </span>
                </div>
              )}
            </div>

            {activeJob.status === "blocked" && (
              <div className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-amber-300 bg-amber-50 p-3 text-xs text-amber-900">
                <div className="flex items-start gap-2">
                  <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
                  <div>
                    <div className="font-semibold">Inference Blocked — Missing Required Models</div>
                    <p className="mt-0.5">{activeJob.error_message}</p>
                    {missingModels.length > 0 && (
                      <p className="mt-1 font-mono text-[11px]">
                        Missing: {missingModels.join(", ")} (place in models/detection/ and models/classification/)
                      </p>
                    )}
                  </div>
                </div>
                <Link href="/models">
                  <Button size="xs" variant="outline">
                    Open Model Management
                  </Button>
                </Link>
              </div>
            )}

            {activeJob.status === "failed" && activeJob.error_message && (
              <div className="rounded-md border border-red-200 bg-red-50 p-3 text-xs text-red-800">
                <strong>Error:</strong> {activeJob.error_message}
              </div>
            )}

            {/* Immutable Active/Job Configuration */}
            {(() => {
              let parsedCfg: Record<string, unknown> | null = null;
              try {
                parsedCfg = activeJob.config_json ? JSON.parse(activeJob.config_json) : null;
              } catch {
                parsedCfg = null;
              }
              if (!parsedCfg) return null;
              return (
                <div className="rounded-md border bg-muted/20 p-2.5 text-[11px]">
                  <div className="mb-1 font-semibold text-foreground">
                    Locked Job Configuration (Immutable for {activeJob.id.slice(0, 8)})
                  </div>
                  <div className="grid grid-cols-2 gap-x-4 gap-y-1 font-mono sm:grid-cols-4">
                    <span>
                      Mode: <strong>{String(parsedCfg.mode || activeJob.mode)}</strong>
                    </span>
                    <span>
                      Sampling:{" "}
                      <strong>
                        {parsedCfg.sampling_mode === "all_frames"
                          ? "All frames"
                          : parsedCfg.target_sampling_fps
                            ? `${String(parsedCfg.target_sampling_fps)} FPS (${String(parsedCfg.sampling_mode || "fixed_fps")})`
                            : `1/${activeJob.sample_interval} frames`}
                      </strong>
                    </span>
                    <span>
                      Source FPS:{" "}
                      <strong>
                        {parsedCfg.source_video_fps ? `${String(parsedCfg.source_video_fps)}` : "—"}
                      </strong>
                    </span>
                    <span>
                      Resolution / Runtime:{" "}
                      <strong>
                        {String(parsedCfg.resolved_detection_image_size || parsedCfg.detection_image_size || 1280)}px (
                        {String(parsedCfg.resolved_detection_runtime || parsedCfg.detection_runtime || "auto")})
                      </strong>
                    </span>
                    <span>
                      Est. Sampled:{" "}
                      <strong>{String(parsedCfg.estimated_sampled_frames ?? "—")}</strong>
                    </span>
                    <span>
                      Det Conf:{" "}
                      <strong>
                        {parsedCfg.detection_confidence_threshold !== undefined
                          ? `${Math.round(Number(parsedCfg.detection_confidence_threshold) * 100)}% (${Number(parsedCfg.detection_confidence_threshold).toFixed(2)})`
                          : "—"}
                      </strong>
                    </span>
                    <span>
                      Filter Policy:{" "}
                      <strong>{String(parsedCfg.detection_filtering_mode || "two_stage_collect")}</strong>
                    </span>
                    <span>
                      Video Output:{" "}
                      <strong>{String(parsedCfg.annotated_video_resolution || "720p")}</strong>
                    </span>
                  </div>
                </div>
              );
            })()}

            {/* Image Processing Real Metrics vs Video Config Strip */}
            {isImageWorkflow ? (() => {
              const stStats = (name: string): Record<string, unknown> => {
                const st = activeJob.stages.find((s) => s.stage_name === name);
                try {
                  return st?.stats_json ? (JSON.parse(st.stats_json) as Record<string, unknown>) : {};
                } catch {
                  return {};
                }
              };
              const sScan = stStats("image_input_scan");
              const sMeta = stStats("image_metadata_extraction");
              const sDup = stStats("image_duplicate_check");
              const sDet = stStats("image_detection_and_cropping");
              const sCls = stStats("image_classification");
              const sAsset = stStats("image_asset_creation");
              const sExp = stStats("image_export_generation");
              const durSec =
                activeJob.started_at && activeJob.completed_at
                  ? Math.max(
                      0.01,
                      (new Date(activeJob.completed_at).getTime() -
                        new Date(activeJob.started_at).getTime()) /
                        1000
                    )
                  : 0;
              const totImgs = Number(sScan.valid_images ?? sScan.total_images_found ?? 0);
              const thr = durSec > 0 && totImgs > 0 ? (totImgs / durSec).toFixed(2) : "—";
              const clsCounts = (sCls.classification_counts as Record<string, number>) || {};
              const isMultiViewStats =
                sDet.proposed_pole_groups !== undefined || sDup.proposed_pole_groups !== undefined;
              const mvStats = sDet.proposed_pole_groups !== undefined ? sDet : sDup;
              return (
                <div className="rounded-md border bg-muted/20 p-2.5 text-[11px]">
                  <div className="mb-1.5 font-semibold text-foreground">
                    Geotagged Image Processing Monitor
                  </div>
                  <div className="grid grid-cols-2 gap-2 font-mono sm:grid-cols-4">
                    <div>Total Scanned: <strong>{String(totImgs)}</strong></div>
                    <div>Valid GPS: <strong>{String(sMeta.images_with_gps ?? "—")}</strong></div>
                    <div>Missing GPS: <strong>{String(sMeta.images_without_gps ?? "—")}</strong></div>
                    <div>DJI Metadata: <strong>{String(sScan.images_with_dji_metadata ?? "—")}</strong></div>
                    {isMultiViewStats && (
                      <>
                        <div>Top Candidates: <strong>{String(mvStats.top_view_candidates ?? "—")}</strong></div>
                        <div>Full Candidates: <strong>{String(mvStats.full_view_candidates ?? "—")}</strong></div>
                        <div>Proposed Groups: <strong>{String(mvStats.proposed_pole_groups ?? "—")}</strong></div>
                        <div>Complete / Incomp: <strong>{String(mvStats.complete_groups ?? 0)} / {String(mvStats.incomplete_groups ?? 0)}</strong></div>
                        <div>Ambiguous Groups: <strong>{String(mvStats.ambiguous_groups ?? 0)}</strong></div>
                        <div>Resolved Assets: <strong>{String(sAsset.assets_created ?? mvStats.proposed_pole_groups ?? "—")}</strong></div>
                        <div>Duplicate Cands: <strong>{String(mvStats.duplicate_candidates ?? sDup.possible_duplicate_pairs ?? 0)}</strong></div>
                        <div>Exported Assets: <strong>{String(sExp.included_assets ?? "—")}</strong></div>
                      </>
                    )}
                    {!isMultiViewStats && (
                      <>
                        <div>Dup Consolidated: <strong>{String(sDup.exact_duplicates_consolidated ?? "—")}</strong></div>
                        <div>Possible Dup Pairs: <strong>{String(sDup.possible_duplicate_pairs ?? "—")}</strong></div>
                        <div>Resolved Assets: <strong>{String(sAsset.assets_created ?? "—")}</strong></div>
                        <div>Exported Assets: <strong>{String(sExp.included_assets ?? "—")}</strong></div>
                      </>
                    )}
                    <div>Review Required: <strong>{String(sAsset.review_required_assets ?? "—")}</strong></div>
                    <div>Duration: <strong>{durSec > 0 ? `${durSec.toFixed(1)}s` : "—"}</strong></div>
                    <div>Throughput: <strong>{thr} img/s</strong></div>
                  </div>
                  {Object.keys(clsCounts).length > 0 && (
                    <div className="mt-2 font-mono text-[11px] text-muted-foreground">
                      Classes:{" "}
                      {Object.entries(clsCounts)
                        .map(([k, v]) => `${k}=${v}`)
                        .join(" · ")}
                    </div>
                  )}
                </div>
              );
            })() : null}

            {/* Stage Breakdown Table */}
            {(() => {
              const detSt = activeJob.stages.find((s) => s.stage_name === "detection_and_tracking");
              const geoSt = activeJob.stages.find((s) => s.stage_name === "geolocation_and_classification");
              const assetSt = activeJob.stages.find((s) => s.stage_name === "asset_association_and_views");
              let detStats: Record<string, unknown> = {};
              let geoStats: Record<string, unknown> = {};
              let assetStats: Record<string, unknown> = {};
              try {
                if (detSt?.stats_json) detStats = JSON.parse(detSt.stats_json) as Record<string, unknown>;
                if (geoSt?.stats_json) geoStats = JSON.parse(geoSt.stats_json) as Record<string, unknown>;
                if (assetSt?.stats_json) assetStats = JSON.parse(assetSt.stats_json) as Record<string, unknown>;
              } catch {
                // ignore malformed stage stats
              }
              const hasMetrics =
                detStats.raw_detector_predictions !== undefined ||
                detStats.accepted_detections !== undefined ||
                detStats.total_detections !== undefined;
              if (!hasMetrics) return null;
              const rawPred = detStats.raw_detector_predictions ?? detStats.total_detections ?? "—";
              const accDet = detStats.accepted_detections ?? detStats.total_detections ?? "—";
              const filtLow = detStats.filtered_low_confidence_detections ?? 0;
              const invBox = detStats.invalid_bounding_boxes ?? 0;
              const unsupCls = detStats.unsupported_detector_classes ?? 0;
              const supTrack = detStats.low_confidence_track_support_count ?? 0;
              const suspHigh = geoStats.suspicious_high_confidence_candidates ?? "—";
              const finalAssets = geoStats.final_physical_asset_candidates ?? assetStats.physical_assets ?? "—";
              return (
                <div className="rounded-md border bg-muted/20 p-2.5 text-[11px]">
                  <div className="mb-1.5 flex items-center justify-between">
                    <span className="font-semibold text-foreground">
                      Detection Filtering vs Physical Asset Counts
                    </span>
                    <span className="text-[10px] text-muted-foreground">
                      Raw predictions remain separate from deduplicated physical poles
                    </span>
                  </div>
                  <div className="grid grid-cols-2 gap-2 font-mono sm:grid-cols-4">
                    <div>Raw Predictions: <strong>{String(rawPred)}</strong></div>
                    <div>Accepted Detections: <strong>{String(accDet)}</strong></div>
                    <div>Filtered Low-Conf: <strong>{String(filtLow)}</strong></div>
                    <div>Track Support (&lt;Acc): <strong>{String(supTrack)}</strong></div>
                    <div>Invalid Boxes: <strong>{String(invBox)}</strong></div>
                    <div>Unsupported Classes: <strong>{String(unsupCls)}</strong></div>
                    <div>Suspicious High-Conf: <strong>{String(suspHigh)}</strong></div>
                    <div className="text-primary">Final Pole Candidates: <strong>{String(finalAssets)}</strong></div>
                  </div>
                </div>
              );
            })()}

            <div className="overflow-x-auto rounded-md border">
              <table className="w-full text-left text-xs">
                <thead className="border-b bg-muted/50 text-[11px] text-muted-foreground uppercase">
                  <tr>
                    <th className="p-2 font-semibold">Stage</th>
                    <th className="p-2 font-semibold">Status</th>
                    <th className="p-2 font-semibold">Duration</th>
                    <th className="p-2 font-semibold">Stats / Details</th>
                  </tr>
                </thead>
                <tbody className="divide-y">
                  {activeJob.stages.map((st) => {
                    let parsedStats: Record<string, unknown> | null = null;
                    try {
                      parsedStats = st.stats_json ? JSON.parse(st.stats_json) : null;
                    } catch {
                      parsedStats = null;
                    }
                    return (
                      <tr key={st.stage_name} className="hover:bg-muted/30">
                        <td className="p-2 font-medium">
                          {STAGE_LABELS[st.stage_name] || st.stage_name}
                        </td>
                        <td className="p-2">
                          <StatusBadge status={st.status} />
                        </td>
                        <td className="p-2 font-mono text-[11px] tabular-nums">
                          {formatDuration(st.started_at, st.completed_at)}
                        </td>
                        <td className="p-2 text-[11px] text-muted-foreground">
                          {st.error_details ? (
                            <span className="text-red-700 dark:text-red-300">{st.error_details}</span>
                          ) : parsedStats ? (
                            <span className="font-mono">
                              {Object.entries(parsedStats)
                                .map(([k, v]) => `${k}=${String(v)}`)
                                .join(" · ")}
                            </span>
                          ) : (
                            "—"
                          )}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            {jobs.length > 1 && (
              <div className="text-[11px] text-muted-foreground">
                Previous jobs for this survey:{" "}
                {jobs.slice(0, 5).map((j) => (
                  <button
                    key={j.id}
                    type="button"
                    onClick={() => setActiveJob(j)}
                    className={`mr-2 underline ${j.id === activeJob.id ? "font-semibold text-foreground" : ""}`}
                  >
                    {j.mode} ({j.status})
                  </button>
                ))}
              </div>
            )}
          </CardContent>
        </Card>
      )}

      {activeJob && !isImageWorkflow && (isRunning || activeJob.mode !== "prepare_only") && (
        <LiveInferencePanel
          surveyId={surveyId}
          activeJobRunning={isRunning}
          onNavigateTab={onNavigateTab}
        />
      )}

      {logsOpen && (
        <Card>
          <CardHeader className="flex flex-row items-center justify-between">
            <CardTitle className="text-sm">Application & Stage Logs (tail)</CardTitle>
            <Button size="xs" variant="ghost" onClick={() => setLogsOpen(false)}>
              Close
            </Button>
          </CardHeader>
          <CardContent>
            <pre className="max-h-64 overflow-auto rounded bg-slate-950 p-3 font-mono text-[11px] text-slate-200">
              {logs.length > 0 ? logs.join("\n") : "No log entries found."}
            </pre>
          </CardContent>
        </Card>
      )}
    </div>
  );
}
