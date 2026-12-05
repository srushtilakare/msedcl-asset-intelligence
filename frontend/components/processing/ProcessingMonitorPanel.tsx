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
import type { ProcessingJob, ProcessSurveyPayload } from "@/types";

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
  onJobFinished,
  onNavigateTab,
}: {
  surveyId: string;
  hasSourceFolder: boolean;
  onJobFinished?: () => void;
  onNavigateTab?: (tab: string) => void;
}) {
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
                Job ID: {activeJob.id} · Device: {activeJob.device} · Sample: 1/{activeJob.sample_interval} · Progress: {activeJob.progress_percent.toFixed(0)}%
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
                  <Button size="xs" variant="outline" onClick={() => onNavigateTab("video")}>
                    <FileText className="mr-1 h-3 w-3" /> Inspect Artifacts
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
                      <strong>{String(parsedCfg.detection_confidence_threshold ?? "—")}</strong>
                    </span>
                    <span>
                      Video Output:{" "}
                      <strong>{String(parsedCfg.annotated_video_resolution || "720p")}</strong>
                    </span>
                  </div>
                </div>
              );
            })()}

            {/* Stage Breakdown Table */}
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

      {activeJob && (isRunning || activeJob.mode !== "prepare_only") && (
        <LiveInferencePanel surveyId={surveyId} activeJobRunning={isRunning} />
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
