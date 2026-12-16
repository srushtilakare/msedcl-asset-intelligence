"use client";

import React, { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import { Activity, Download, Eye, Film, Layers, RefreshCw } from "lucide-react";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Button, buttonVariants } from "@/components/ui/button";
import { StatusBadge } from "@/components/shared/StatusBadge";
import { EmptyState } from "@/components/shared/EmptyState";
import { AnnotatedInferenceVideoCard } from "@/components/video/AnnotatedInferenceVideoCard";
import {
  AnnotationLayerToggles,
  CategoryColorLegend,
  DEFAULT_ANNOTATION_LAYERS,
  ModelStatusesStrip,
  formatCategoryDisplay,
  formatConfidencePct,
  formatMaterialDisplay,
  getCategoryHex,
  type AnnotationLayerState,
} from "@/components/video/MultiModelAnnotationShared";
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
  onNavigateTab,
}: {
  surveyId: string;
  activeJobRunning?: boolean;
  onNavigateTab?: (tab: string) => void;
}) {
  const [live, setLive] = useState<LiveInferenceStatus | null>(null);
  const [savedAssets, setSavedAssets] = useState<PhysicalAssetSummary[]>([]);
  const [selectedAssetId, setSelectedAssetId] = useState<string | null>(null);
  const [failedAnnotated, setFailedAnnotated] = useState<Record<string, boolean>>({});
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [layers, setLayers] = useState<AnnotationLayerState>(DEFAULT_ANNOTATION_LAYERS);
  const [useInteractiveOverlay, setUseInteractiveOverlay] = useState<boolean>(true);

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
          <h3 className="text-sm font-semibold">Live Multi-Model Inference & Telemetry Preview</h3>
          {live && <StatusBadge status={live.status} />}
          {live && (
            <span
              className={`rounded border px-1.5 py-0.5 font-mono text-[10px] font-medium ${
                live.is_finalized
                  ? "border-emerald-300 bg-emerald-50 text-emerald-800"
                  : "border-sky-300 bg-sky-50 text-sky-800"
              }`}
            >
              {live.is_finalized ? "Finalized Asset Output" : "Live Preliminary Predictions"}
            </span>
          )}
          {live?.device && (
            <span className="rounded bg-secondary px-1.5 py-0.5 font-mono text-[10px] uppercase">
              Device: {live.device}
            </span>
          )}
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {onNavigateTab ? (
            <Button
              type="button"
              size="xs"
              variant="outline"
              onClick={() => onNavigateTab("video")}
            >
              <Film className="mr-1 h-3 w-3" /> Original Merged Video
            </Button>
          ) : (
            <Link
              href={`/surveys/${surveyId}?tab=video`}
              className={buttonVariants({ size: "xs", variant: "outline" })}
            >
              <Film className="mr-1 h-3 w-3" /> Original Merged Video
            </Link>
          )}
          {live?.merged_video_available && (
            <a
              href={processingService.getMergedVideoDownloadUrl(surveyId)}
              download
              className={buttonVariants({ size: "xs", variant: "outline" })}
            >
              <Download className="mr-1 h-3 w-3" />
              {(live.merged_video_sessions?.length ?? 0) > 1
                ? "Download Merged Videos (ZIP)"
                : "Download Merged Video"}
            </a>
          )}
          {live?.partial_video_available && (
            <a
              href={processingService.getPartialAnnotatedVideoDownloadUrl(surveyId)}
              download
              className={buttonVariants({ size: "xs", variant: "outline" })}
            >
              <Download className="mr-1 h-3 w-3" /> Download Partial Video
            </a>
          )}
          {live?.annotated_video_available && (
            <a
              href={processingService.getFinalAnnotatedVideoDownloadUrl(surveyId)}
              download
              className={buttonVariants({ size: "xs", variant: "default" })}
            >
              <Download className="mr-1 h-3 w-3" /> Download Final Video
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
        <div className="space-y-2">
          <ModelStatusesStrip
            modelStatuses={live.model_statuses}
            classificationMetrics={live.classification_metrics}
          />
          <CategoryColorLegend items={live.category_color_legend} />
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
              {live.has_raw_preview_frame && (
                <div className="flex flex-wrap items-center justify-between gap-2 rounded-md border bg-muted/20 px-2.5 py-1.5">
                  <AnnotationLayerToggles layers={layers} onChange={setLayers} />
                  <Button
                    type="button"
                    size="xs"
                    variant={useInteractiveOverlay ? "default" : "outline"}
                    onClick={() => setUseInteractiveOverlay((v) => !v)}
                  >
                    {useInteractiveOverlay ? "Interactive Vector Overlays" : "Burned-In Server Frame"}
                  </Button>
                </div>
              )}

              {live.has_raw_preview_frame && useInteractiveOverlay ? (
                (() => {
                  const firstDet = live.latest_detections[0];
                  const fw = Number(firstDet?.frame_width || 1920);
                  const fh = Number(firstDet?.frame_height || 1080);
                  return (
                    <div className="relative aspect-video w-full overflow-hidden rounded-md border bg-slate-950">
                      <img
                        src={processingService.getLiveInferenceFrameUrl(surveyId, live.frame_seq, true)}
                        alt={`Live unannotated frame ${live.current_frame_index ?? 0}`}
                        className="h-full w-full object-contain"
                      />
                      <svg
                        viewBox={`0 0 ${fw} ${fh}`}
                        preserveAspectRatio="xMidYMid meet"
                        className="pointer-events-none absolute inset-0 h-full w-full"
                      >
                        {live.latest_detections.map((d, idx) => {
                          const bbox = d.bounding_box || [];
                          if (bbox.length !== 4) return null;
                          const [bx1, by1, bx2, by2] = bbox;
                          const w = Math.max(4, bx2 - bx1);
                          const h = Math.max(4, by2 - by1);
                          const hex = getCategoryHex(d.predicted_class);
                          const idLabel = d.asset_id
                            ? d.asset_id
                            : d.track_id !== undefined
                              ? `Pole #${String(d.track_id).padStart(3, "0")}`
                              : "Pole";
                          const lines: string[] = [];
                          const headParts: string[] = [];
                          if (layers.ids) headParts.push(idLabel);
                          if (layers.detectionConfidence && typeof d.detection_confidence === "number") {
                            headParts.push(`Det: ${(d.detection_confidence * 100).toFixed(1)}%`);
                          }
                          if (headParts.length > 0) lines.push(headParts.join(" | "));
                          if (layers.electrical) {
                            const cat = formatCategoryDisplay(d.predicted_class, d.classification_status);
                            const cPct =
                              d.predicted_class && typeof d.classification_confidence === "number"
                                ? ` | ${(d.classification_confidence * 100).toFixed(1)}%`
                                : "";
                            lines.push(`Category: ${cat}${cPct}`);
                          }
                          if (layers.material) {
                            const mat = formatMaterialDisplay(d.pole_material, d.material_status);
                            const mPct =
                              d.pole_material && typeof d.material_confidence === "number"
                                ? ` | ${(d.material_confidence * 100).toFixed(1)}%`
                                : "";
                            const unv = d.pole_material && d.material_mapping_verified === false ? " (Unverified)" : "";
                            lines.push(`Material: ${mat}${mPct}${unv}`);
                          }
                          const scaleFactor = Math.max(1, fw / 1280);
                          const fontSize = Math.round(16 * scaleFactor);
                          const cardH = Math.max(24 * scaleFactor, lines.length * (fontSize + 6) + 10);
                          const cardW = Math.min(fw * 0.45, Math.max(220 * scaleFactor, Math.max(...lines.map((l) => l.length), 12) * fontSize * 0.6));
                          const cardX = Math.max(4, Math.min(fw - cardW - 4, bx1));
                          const cardY = by1 - cardH - 6 > 4 ? by1 - cardH - 6 : Math.min(fh - cardH - 4, by2 + 6);
                          return (
                            <g key={`${d.detection_id || idx}`}>
                              {layers.boxes && (
                                <rect
                                  x={bx1}
                                  y={by1}
                                  width={w}
                                  height={h}
                                  fill="none"
                                  stroke={hex}
                                  strokeWidth={Math.max(2, 3 * scaleFactor)}
                                />
                              )}
                              {lines.length > 0 && (
                                <g>
                                  <rect
                                    x={cardX}
                                    y={cardY}
                                    width={cardW}
                                    height={cardH}
                                    rx={4}
                                    fill="rgba(15,23,42,0.88)"
                                    stroke={hex}
                                    strokeWidth={1.5 * scaleFactor}
                                  />
                                  {lines.map((ln, lIdx) => (
                                    <text
                                      key={lIdx}
                                      x={cardX + 8 * scaleFactor}
                                      y={cardY + (lIdx + 1) * (fontSize + 5)}
                                      fill="#f8fafc"
                                      fontSize={fontSize}
                                      fontFamily="monospace"
                                    >
                                      {ln}
                                    </text>
                                  ))}
                                </g>
                              )}
                            </g>
                          );
                        })}
                      </svg>
                    </div>
                  );
                })()
              ) : (
                <img
                  src={processingService.getLiveInferenceFrameUrl(surveyId, live.frame_seq)}
                  alt={`Live inference frame ${live.current_frame_index ?? 0}`}
                  className="aspect-video w-full rounded-md border bg-slate-950 object-contain"
                />
              )}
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
                <div className="max-h-48 overflow-y-auto rounded border">
                  <table className="w-full text-left font-mono text-[11px]">
                    <thead className="border-b bg-muted/40">
                      <tr>
                        <th className="p-1.5">ID</th>
                        <th className="p-1.5">Det</th>
                        <th className="p-1.5">Category</th>
                        <th className="p-1.5">Material</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y">
                      {live.latest_detections.map((d, idx) => (
                        <tr key={`${d.detection_id || idx}`}>
                          <td className="p-1.5">
                            {d.asset_id || (d.track_id !== undefined ? `#${String(d.track_id).padStart(3, "0")}` : "—")}
                          </td>
                          <td className="p-1.5">
                            {formatConfidencePct(d.detection_confidence)}
                          </td>
                          <td className="p-1.5">
                            <span className="inline-flex items-center gap-1">
                              <span
                                className="inline-block h-2 w-2 rounded-full"
                                style={{ backgroundColor: getCategoryHex(d.predicted_class) }}
                              />
                              <span>
                                {formatCategoryDisplay(d.predicted_class, d.classification_status)}
                                {d.predicted_class && typeof d.classification_confidence === "number"
                                  ? ` (${formatConfidencePct(d.classification_confidence)})`
                                  : ""}
                                {d.review_required ? " · Review" : ""}
                              </span>
                            </span>
                          </td>
                          <td className="p-1.5">
                            {formatMaterialDisplay(d.pole_material, d.material_status)}
                            {d.pole_material && typeof d.material_confidence === "number"
                              ? ` (${formatConfidencePct(d.material_confidence)})`
                              : ""}
                            {d.pole_material && d.material_mapping_verified === false ? " *" : ""}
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
                            T{c.track_id ?? "?"} · {formatCategoryDisplay(c.predicted_class, c.classification_status)} ·{" "}
                            {formatMaterialDisplay(c.pole_material, c.material_status)}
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
                <Link
                  href={`/assets/${selectedAssetId}`}
                  className={buttonVariants({ size: "xs", variant: "outline" })}
                >
                  Open Asset Dossier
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
