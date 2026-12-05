"use client";

import React, { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import { Activity, Download, Eye, Film, Layers, RefreshCw } from "lucide-react";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { StatusBadge } from "@/components/shared/StatusBadge";
import { EmptyState } from "@/components/shared/EmptyState";
import { AnnotatedInferenceVideoCard } from "@/components/video/AnnotatedInferenceVideoCard";
import { assetService } from "@/services/asset-service";
import { processingService } from "@/services/processing-service";
import type { LiveInferenceStatus, PhysicalAssetSummary } from "@/types";

function formatEta(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined || !Number.isFinite(seconds)) return "—";
  if (seconds < 60) return `${Math.round(seconds)}s`;
  const mins = Math.floor(seconds / 60);
  const secs = Math.round(seconds % 60);
  return `${mins}m ${secs}s`;
}

export function LiveInferencePanel({
  surveyId,
  activeJobRunning,
}: {
  surveyId: string;
  activeJobRunning?: boolean;
}) {
  const [live, setLive] = useState<LiveInferenceStatus | null>(null);
  const [savedAssets, setSavedAssets] = useState<PhysicalAssetSummary[]>([]);
  const [selectedAssetId, setSelectedAssetId] = useState<string | null>(null);
  const [failedAnnotated, setFailedAnnotated] = useState<Record<string, boolean>>({});
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadSavedAnnotated = useCallback(async () => {
    try {
      const assets = await assetService.listSurveyAssets(surveyId);
      setSavedAssets(assets);
      if (assets.length > 0) {
        setSelectedAssetId((prev) =>
          prev && assets.some((a) => a.id === prev) ? prev : assets[0].id
        );
      }
    } catch {
      // Ignore if assets are not yet persisted
    }
  }, [surveyId]);

  const poll = useCallback(async () => {
    try {
      const res = await processingService.getLiveInferenceStatus(surveyId);
      setLive(res);
      setError(null);
      if (res.status === "completed") {
        void loadSavedAnnotated();
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to fetch live inference state.");
    } finally {
      setLoading(false);
    }
  }, [surveyId, loadSavedAnnotated]);

  useEffect(() => {
    void Promise.resolve().then(() => {
      void poll();
      void loadSavedAnnotated();
    });
  }, [poll, loadSavedAnnotated]);

  const shouldPoll = Boolean(activeJobRunning || live?.status === "running");

  useEffect(() => {
    if (!shouldPoll) return;
    const timer = window.setInterval(() => {
      void poll();
    }, 900);
    return () => window.clearInterval(timer);
  }, [shouldPoll, poll]);

  if (loading && !live) {
    return (
      <p className="py-8 text-center text-xs text-muted-foreground">
        Loading live inference telemetry...
      </p>
    );
  }

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Eye className="h-4 w-4 text-primary" />
          <h3 className="text-sm font-semibold">Live Pole Detection & Telemetry Preview</h3>
          {live && <StatusBadge status={live.status} />}
          {live?.device && (
            <span className="rounded bg-secondary px-1.5 py-0.5 font-mono text-[10px] uppercase">
              Device: {live.device}
            </span>
          )}
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <Link href={`/surveys/${surveyId}?tab=video`}>
            <Button size="xs" variant="outline">
              <Film className="mr-1 h-3 w-3" /> Original Merged Video
            </Button>
          </Link>
          {live?.partial_video_available && (
            <a href={processingService.getPartialAnnotatedVideoDownloadUrl(surveyId)} download>
              <Button size="xs" variant="outline">
                <Download className="mr-1 h-3 w-3" /> Download Partial Video
              </Button>
            </a>
          )}
          {live?.annotated_video_available && (
            <a href={processingService.getFinalAnnotatedVideoDownloadUrl(surveyId)} download>
              <Button size="xs" variant="default">
                <Download className="mr-1 h-3 w-3" /> Download Final Video
              </Button>
            </a>
          )}
          <Button size="xs" variant="outline" onClick={() => void poll()}>
            <RefreshCw className={`mr-1 h-3 w-3 ${shouldPoll ? "animate-spin" : ""}`} />
            Refresh Preview
          </Button>
        </div>
      </div>

      {error && (
        <div className="rounded border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700">
          {error}
        </div>
      )}

      {/* Real-time Telemetry KPIs */}
      {live?.status_message && (
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-md border bg-muted/40 px-3 py-1.5 text-xs text-muted-foreground">
          <span>
            <span className="font-semibold text-foreground">Status:</span> {live.status_message}
          </span>
          <span className="font-mono text-[11px]">
            Source: {live.source_video_fps ? `${live.source_video_fps} FPS` : "—"} · Target:{" "}
            {live.sampling_mode === "all_frames"
              ? "All frames"
              : live.target_sampling_fps
                ? `${live.target_sampling_fps} FPS`
                : "Interval"}{" "}
            · Elapsed: {formatEta(live.elapsed_seconds)} · Remaining: {formatEta(live.eta_seconds)}
            {live.annotated_segments_count !== undefined && live.annotated_segments_count > 0
              ? ` · Video Segments: ${live.annotated_segments_count}`
              : ""}
          </span>
        </div>
      )}
      {live && (
        <div className="grid gap-2.5 sm:grid-cols-3 lg:grid-cols-6">
          <Card size="sm">
            <CardHeader className="pb-1">
              <CardDescription className="text-[11px]">Processing Rate</CardDescription>
              <CardTitle className="font-mono text-base tabular-nums">
                {live.processing_fps.toFixed(2)} FPS
              </CardTitle>
            </CardHeader>
          </Card>
          <Card size="sm">
            <CardHeader className="pb-1">
              <CardDescription className="text-[11px]">Frames Processed</CardDescription>
              <CardTitle className="font-mono text-base tabular-nums">
                {live.frames_processed}
                {live.total_sampled_frames ? ` / ${live.total_sampled_frames}` : ""}
              </CardTitle>
            </CardHeader>
          </Card>
          <Card size="sm">
            <CardHeader className="pb-1">
              <CardDescription className="text-[11px]">Raw Detections</CardDescription>
              <CardTitle className="font-mono text-base tabular-nums">
                {live.total_detections}
              </CardTitle>
            </CardHeader>
          </Card>
          <Card size="sm">
            <CardHeader className="pb-1">
              <CardDescription className="text-[11px]">Active Tracks</CardDescription>
              <CardTitle className="font-mono text-base tabular-nums">
                {live.active_tracks}
              </CardTitle>
            </CardHeader>
          </Card>
          <Card size="sm">
            <CardHeader className="pb-1">
              <CardDescription className="text-[11px]">
                {live.status === "completed" && savedAssets.length > 0
                  ? "Finalized Physical Assets"
                  : "Estimated Live Assets"}
              </CardDescription>
              <CardTitle className="font-mono text-base tabular-nums">
                {live.status === "completed" && savedAssets.length > 0
                  ? savedAssets.length
                  : live.estimated_assets}
              </CardTitle>
            </CardHeader>
          </Card>
          <Card size="sm">
            <CardHeader className="pb-1">
              <CardDescription className="text-[11px]">Valid Crops</CardDescription>
              <CardTitle className="font-mono text-base tabular-nums">
                {live.selected_crops}
              </CardTitle>
            </CardHeader>
          </Card>
        </div>
      )}

      {!live || !live.has_preview_frame ? (
        <EmptyState
          icon={Activity}
          title="No live inference preview frame yet"
          description="Start Detection Only or Complete Automation to observe real annotated frames, bounding boxes, track IDs, and measured CPU/GPU speed here."
        />
      ) : (
        <div className="grid gap-4 lg:grid-cols-3">
          {/* Annotated Live Frame */}
          <Card className="lg:col-span-2">
            <CardHeader className="pb-2">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <CardTitle className="text-sm">Annotated Inference Stream</CardTitle>
                <span className="font-mono text-[11px] text-muted-foreground">
                  {live.current_source_video || "—"} · Global #{live.current_frame_index ?? "—"}
                  {live.source_frame_index !== null && live.source_frame_index !== undefined
                    ? ` (Clip #${live.source_frame_index})`
                    : ""}{" "}
                  · {live.current_timestamp || "00:00:00.000"}
                </span>
              </div>
              <div className="h-1.5 w-full overflow-hidden rounded-full bg-muted">
                <div
                  className="h-full bg-emerald-600 transition-all"
                  style={{ width: `${Math.min(100, Math.max(0, live.progress_percent))}%` }}
                />
              </div>
            </CardHeader>
            <CardContent className="space-y-3">
              <img
                src={processingService.getLiveInferenceFrameUrl(surveyId, live.frame_seq)}
                alt={`Live inference frame ${live.current_frame_index ?? 0}`}
                className="aspect-video w-full rounded-md border bg-slate-950 object-contain"
              />
              <div className="flex flex-wrap items-center justify-between gap-2 font-mono text-[11px] text-muted-foreground">
                <span>Stage: {live.stage || "—"}</span>
                <span>Progress: {live.progress_percent.toFixed(1)}%</span>
                <span>Frame Sequence: #{live.frame_seq}</span>
              </div>
            </CardContent>
          </Card>

          {/* Latest Frame Detections & Recent Crops */}
          <Card>
            <CardHeader className="pb-2">
              <div className="flex items-center gap-1.5">
                <Layers className="h-4 w-4 text-primary" />
                <CardTitle className="text-sm">Current Detections & Recent Crops</CardTitle>
              </div>
              <CardDescription className="text-[11px]">
                Original-resolution crops captured from verified boxes
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-3 text-xs">
              {live.latest_detections.length === 0 ? (
                <p className="text-[11px] text-muted-foreground">No boxes on latest frame.</p>
              ) : (
                <div className="max-h-40 overflow-y-auto rounded border">
                  <table className="w-full text-left font-mono text-[11px]">
                    <thead className="border-b bg-muted/40">
                      <tr>
                        <th className="p-1.5">Track</th>
                        <th className="p-1.5">Class</th>
                        <th className="p-1.5">Conf</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y">
                      {live.latest_detections.map((d, idx) => (
                        <tr key={`${d.detection_id || idx}`}>
                          <td className="p-1.5">
                            {d.asset_id || (d.track_id !== undefined ? `T${d.track_id}` : "—")}
                          </td>
                          <td className="p-1.5">{d.detected_class || "pole"}</td>
                          <td className="p-1.5">
                            {typeof d.detection_confidence === "number"
                              ? d.detection_confidence.toFixed(3)
                              : "—"}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}

              <div>
                <div className="mb-1.5 text-[11px] font-semibold text-muted-foreground uppercase">
                  Recent Pole Crops ({live.recent_crops.length})
                </div>
                {live.recent_crops.length === 0 ? (
                  <p className="text-[11px] text-muted-foreground">No pole crops saved yet.</p>
                ) : (
                  <div className="grid grid-cols-3 gap-1.5">
                    {live.recent_crops.slice(0, 6).map((c, idx) =>
                      c.crop_path ? (
                        <div
                          key={`${c.detection_id || idx}`}
                          className="overflow-hidden rounded border bg-muted/30"
                        >
                          <img
                            src={processingService.getLiveInferenceCropUrl(surveyId, c.crop_path)}
                            alt={c.detection_id || "Pole crop"}
                            className="h-20 w-full object-contain bg-slate-900"
                          />
                          <div className="truncate px-1 py-0.5 font-mono text-[10px] text-muted-foreground">
                            T{c.track_id ?? "?"} · {c.confidence?.toFixed(2) ?? "—"}
                          </div>
                        </div>
                      ) : null
                    )}
                  </div>
                )}
              </div>
            </CardContent>
          </Card>
        </div>
      )}

      {/* Progressive & Final Annotated Inference Video */}
      <AnnotatedInferenceVideoCard surveyId={surveyId} activeJobRunning={shouldPoll} compact />

      {savedAssets.length > 0 && (
        <Card>
          <CardHeader className="pb-2">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <CardTitle className="text-sm">
                  Saved Annotated Pole Frames ({savedAssets.length})
                </CardTitle>
                <CardDescription className="text-[11px]">
                  Inspect persisted detection evidence frames for consolidated physical poles after processing
                </CardDescription>
              </div>
              {selectedAssetId && (
                <Link href={`/assets/${selectedAssetId}`}>
                  <Button size="xs" variant="outline">
                    Open Asset Dossier
                  </Button>
                </Link>
              )}
            </div>
          </CardHeader>
          <CardContent className="space-y-3">
            <div className="flex flex-wrap gap-1.5">
              {savedAssets.map((a) => (
                <button
                  key={a.id}
                  type="button"
                  onClick={() => setSelectedAssetId(a.id)}
                  className={`rounded border px-2 py-1 font-mono text-[11px] transition-colors ${
                    selectedAssetId === a.id
                      ? "border-primary bg-primary text-primary-foreground"
                      : "bg-background text-foreground hover:bg-muted"
                  }`}
                >
                  {a.asset_code} ({a.predicted_class || "detected"})
                </button>
              ))}
            </div>
            {(() => {
              const chosen = savedAssets.find((a) => a.id === selectedAssetId) || savedAssets[0];
              if (!chosen) return null;
              return (
                <div className="grid gap-3 md:grid-cols-3">
                  <div className="md:col-span-2">
                    {failedAnnotated[chosen.id] ? (
                      <div className="flex aspect-video w-full items-center justify-center rounded border bg-muted/40 text-xs text-muted-foreground">
                        Annotated evidence frame not available for {chosen.asset_code}.
                      </div>
                    ) : (
                      <img
                        src={assetService.getAssetImageUrl(chosen.id, "annotated_frame")}
                        alt={`${chosen.asset_code} annotated frame`}
                        onError={() =>
                          setFailedAnnotated((prev) => ({ ...prev, [chosen.id]: true }))
                        }
                        className="aspect-video w-full rounded border bg-slate-950 object-contain"
                      />
                    )}
                  </div>
                  <div className="space-y-1.5 rounded border bg-muted/30 p-3 text-xs">
                    <div className="font-mono text-sm font-bold">{chosen.asset_code}</div>
                    <div>
                      <span className="text-muted-foreground">Predicted Class:</span>{" "}
                      <span className="font-mono font-medium">
                        {chosen.predicted_class || "Detected Only"}
                      </span>
                    </div>
                    <div>
                      <span className="text-muted-foreground">Detection Conf:</span>{" "}
                      <span className="font-mono">
                        {chosen.detection_confidence?.toFixed(3) ?? "—"}
                      </span>
                    </div>
                    <div>
                      <span className="text-muted-foreground">Source Frame:</span>{" "}
                      <span className="font-mono">#{chosen.source_frame_index ?? "—"}</span>
                    </div>
                    <div>
                      <span className="text-muted-foreground">Global Frame:</span>{" "}
                      <span className="font-mono">#{chosen.global_frame_index ?? "—"}</span>
                    </div>
                    <div>
                      <span className="text-muted-foreground">Timestamp:</span>{" "}
                      <span className="font-mono">{chosen.recording_timestamp || "—"}</span>
                    </div>
                    <div>
                      <span className="text-muted-foreground">Review:</span>{" "}
                      <StatusBadge status={chosen.review_required ? "requires_review" : "confident"} />
                    </div>
                  </div>
                </div>
              );
            })()}
          </CardContent>
        </Card>
      )}
    </div>
  );
}
