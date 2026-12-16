"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  Download,
  Film,
  Maximize2,
  RefreshCw,
  Sparkles,
  Video,
} from "lucide-react";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Button, buttonVariants } from "@/components/ui/button";
import { StatusBadge } from "@/components/shared/StatusBadge";
import {
  PlaybackSpeedControl,
  applyVideoPlaybackSpeed,
} from "@/components/video/PlaybackSpeedControl";
import {
  AnnotationLayerToggles,
  CategoryColorLegend,
  DEFAULT_ANNOTATION_LAYERS,
  ModelStatusesStrip,
  formatConfidencePct,
  getCategoryHex,
  type AnnotationLayerState,
} from "@/components/video/MultiModelAnnotationShared";
import { processingService } from "@/services/processing-service";
import type {
  AnnotatedVideoOverlaysResponse,
  AnnotatedVideoStatusResponse,
  TrackClassificationMetrics,
} from "@/types";

function formatBytes(bytes: number | undefined | null): string {
  if (!bytes || bytes <= 0) return "—";
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function AnnotatedInferenceVideoCard({
  surveyId,
  activeJobRunning = false,
  compact = false,
}: {
  surveyId: string;
  activeJobRunning?: boolean;
  compact?: boolean;
}) {
  const [statusData, setStatusData] = useState<AnnotatedVideoStatusResponse | null>(null);
  const [viewMode, setViewMode] = useState<"final" | "partial" | "segment">("final");
  const [selectedSegment, setSelectedSegment] = useState<number>(1);
  const [playbackSpeed, setPlaybackSpeed] = useState<number>(1);
  const [cacheBust, setCacheBust] = useState<number>(0);
  const [reconstructing, setReconstructing] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [message, setMessage] = useState<string | null>(null);
  const [overlays, setOverlays] = useState<AnnotatedVideoOverlaysResponse | null>(null);
  const [currentVideoTime, setCurrentVideoTime] = useState<number>(0);
  const [layers, setLayers] = useState<AnnotationLayerState>(DEFAULT_ANNOTATION_LAYERS);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const syncingSpeedRef = useRef<boolean>(false);

  const syncVideoSpeed = useCallback((el: HTMLVideoElement | null, spd: number) => {
    if (!el) return;
    syncingSpeedRef.current = true;
    applyVideoPlaybackSpeed(el, spd);
    window.setTimeout(() => {
      syncingSpeedRef.current = false;
    }, 0);
  }, []);

  const loadStatus = useCallback(async () => {
    try {
      const res = await processingService.getAnnotatedVideoStatus(surveyId);
      setStatusData(res);
      setError(null);
      if (res.final_available) {
        setViewMode((prev) => (prev === "segment" ? prev : "final"));
      } else if (res.partial_available) {
        setViewMode((prev) => (prev === "segment" ? prev : "partial"));
      }
      if (res.overlays_available) {
        try {
          const ov = await processingService.getAnnotatedVideoOverlays(surveyId);
          setOverlays(ov);
        } catch {
          // Non-fatal if overlays metadata is not ready yet
        }
      } else {
        setOverlays(null);
      }
      const segs = res.segments_manifest?.segments || [];
      if (segs.length > 0) {
        setSelectedSegment((prev) =>
          segs.some((s) => s.segment_index === prev) ? prev : segs[segs.length - 1].segment_index
        );
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load annotated video status.");
    } finally {
      setLoading(false);
    }
  }, [surveyId]);

  useEffect(() => {
    void Promise.resolve().then(() => loadStatus());
  }, [loadStatus]);

  useEffect(() => {
    if (!activeJobRunning) return;
    const timer = window.setInterval(() => {
      void loadStatus();
    }, 4000);
    return () => window.clearInterval(timer);
  }, [activeJobRunning, loadStatus]);

  const handleRefreshStream = async () => {
    setCacheBust(Date.now());
    await loadStatus();
  };

  const handleReconstruct = async () => {
    setReconstructing(true);
    setError(null);
    setMessage(null);
    try {
      await processingService.reconstructAnnotatedVideo(surveyId, {
        resolution_preset: "720p",
        timing_mode: "source_duration",
      });
      setMessage(
        "Annotated inference video reconstructed from persisted detection records without repeating inference."
      );
      setCacheBust(Date.now());
      await loadStatus();
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Failed to reconstruct annotated inference video."
      );
    } finally {
      setReconstructing(false);
    }
  };

  const handleFullscreen = () => {
    const el = videoRef.current;
    if (el && el.requestFullscreen) {
      void el.requestFullscreen();
    }
  };

  const finalMeta = statusData?.final_metadata;
  const segManifest = statusData?.segments_manifest;
  const segments = segManifest?.segments || [];
  const finalAvail = Boolean(statusData?.final_available);
  const partialAvail = Boolean(statusData?.partial_available);
  const readiness = statusData?.reconstruction_readiness;

  const activeSrc =
    viewMode === "final" && finalAvail
      ? processingService.getAnnotatedVideoStreamUrl(surveyId, false, cacheBust)
      : viewMode === "segment" && segments.length > 0
        ? processingService.getAnnotatedVideoSegmentUrl(surveyId, selectedSegment)
        : partialAvail
          ? processingService.getAnnotatedVideoStreamUrl(surveyId, true, cacheBust)
          : null;

  useEffect(() => {
    syncVideoSpeed(videoRef.current, playbackSpeed);
  }, [playbackSpeed, activeSrc, viewMode, selectedSegment, syncVideoSpeed]);

  if (loading && !statusData) {
    return (
      <Card>
        <CardContent className="py-6 text-center text-xs text-muted-foreground">
          Checking annotated inference video status...
        </CardContent>
      </Card>
    );
  }

  const speedAnomalyDetected = Boolean(
    finalAvail &&
      finalMeta &&
      (finalMeta.preserves_source_duration === false ||
        (finalMeta.sampling_mode === "legacy_interval" && Number(finalMeta.encoder_fps || 0) >= 15))
  );

  const displayStatus = finalAvail
    ? "completed"
    : partialAvail
      ? activeJobRunning
        ? "running"
        : segManifest?.status || "partial"
      : "unavailable";

  const durationSec =
    viewMode === "final" && finalMeta?.duration_seconds
      ? finalMeta.duration_seconds
      : viewMode === "segment"
        ? segments.find((s) => s.segment_index === selectedSegment)?.duration_seconds
        : segManifest?.total_duration_seconds;

  const fileSize =
    viewMode === "final" && finalMeta?.file_size_bytes
      ? finalMeta.file_size_bytes
      : viewMode === "segment"
        ? segments.find((s) => s.segment_index === selectedSegment)?.size_bytes
        : segments.reduce((acc, s) => acc + (s.size_bytes || 0), 0);

  return (
    <Card>
      <CardHeader className="flex flex-row flex-wrap items-center justify-between gap-2">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <Film className="h-4 w-4 text-primary" />
            <CardTitle className="text-base">Annotated Inference Video</CardTitle>
            <StatusBadge status={displayStatus} />
            {(finalAvail || partialAvail) && (
              <span
                className={`rounded border px-1.5 py-0.5 font-mono text-[10px] font-medium ${
                  statusData?.is_finalized
                    ? "border-emerald-300 bg-emerald-50 text-emerald-800"
                    : "border-sky-300 bg-sky-50 text-sky-800"
                }`}
              >
                {statusData?.is_finalized ? "Finalized Multi-Model Video" : "Live / Preliminary Video"}
              </span>
            )}
            {segManifest?.preserves_source_duration !== undefined && (
              <span className="rounded border bg-secondary px-1.5 py-0.5 font-mono text-[10px]">
                {segManifest.preserves_source_duration
                  ? "Source Duration Preserved"
                  : "Accelerated Sampled Playback"}
              </span>
            )}
          </div>
          <CardDescription className="text-xs">
            Progressive H.264 MP4 combining RT-DETR pole detection, ConvNeXt-Tiny electrical category, and ConvNeXtV2-Large material predictions (no second detection pass).
          </CardDescription>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {statusData?.merged_video_available && (
            <a
              href={processingService.getMergedVideoDownloadUrl(surveyId)}
              download
              className={buttonVariants({ size: "xs", variant: "outline" })}
            >
              <Download className="mr-1 h-3 w-3" />
              {(statusData.merged_video_sessions?.length ?? 0) > 1
                ? "Download Merged Videos (ZIP)"
                : "Download Merged Video"}
            </a>
          )}
          {partialAvail && (
            <a
              href={processingService.getPartialAnnotatedVideoDownloadUrl(surveyId)}
              download
              className={buttonVariants({ size: "xs", variant: "outline" })}
            >
              <Download className="mr-1 h-3 w-3" /> Download Partial Inference Video
            </a>
          )}
          {finalAvail && (
            <a
              href={processingService.getFinalAnnotatedVideoDownloadUrl(surveyId)}
              download
              className={buttonVariants({ size: "xs", variant: "default" })}
            >
              <Download className="mr-1 h-3 w-3" /> Download Final Annotated Inference Video
            </a>
          )}
          {(finalAvail || partialAvail) && readiness?.can_reconstruct && !activeJobRunning && (
            <Button
              size="xs"
              variant={speedAnomalyDetected ? "default" : "outline"}
              disabled={reconstructing}
              onClick={() => void handleReconstruct()}
              title="Rebuild annotated MP4 at normal 1x source duration without rerunning inference"
            >
              <Sparkles className="mr-1 h-3 w-3" />
              {reconstructing ? "Rebuilding 1x..." : "Rebuild Normal Speed (1x)"}
            </Button>
          )}
          <Button size="xs" variant="outline" onClick={() => void handleRefreshStream()}>
            <RefreshCw className={`mr-1 h-3 w-3 ${activeJobRunning ? "animate-spin" : ""}`} />
            Refresh
          </Button>
        </div>
      </CardHeader>

      <CardContent className="space-y-3">
        {error && (
          <div className="rounded border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700">
            {error}
          </div>
        )}
        <ModelStatusesStrip
          modelStatuses={statusData?.model_statuses}
          classificationMetrics={
            statusData?.performance_metrics as TrackClassificationMetrics | undefined
          }
        />
        <CategoryColorLegend items={statusData?.category_color_legend} />
        {message && (
          <div className="rounded border border-emerald-200 bg-emerald-50 px-3 py-2 text-xs text-emerald-800">
            {message}
          </div>
        )}
        {speedAnomalyDetected && (
          <div className="flex flex-wrap items-center justify-between gap-2 rounded border border-amber-300 bg-amber-50 px-3 py-2 text-xs text-amber-900">
            <span>
              This annotated video was encoded at{" "}
              <strong className="font-mono">{finalMeta?.encoder_fps} FPS</strong> ({finalMeta?.duration_seconds}s)
              and plays faster than real time. Click <strong>Rebuild Normal Speed (1x)</strong> to normalize duration without rerunning inference.
            </span>
          </div>
        )}

        {/* Mode / Progressive Segment Controls */}
        {(finalAvail || partialAvail) && (
          <div className="flex flex-wrap items-center justify-between gap-2 rounded-md border bg-muted/20 p-2">
            <div className="flex flex-wrap items-center gap-1.5">
              {finalAvail && (
                <Button
                  type="button"
                  size="xs"
                  variant={viewMode === "final" ? "default" : "outline"}
                  onClick={() => setViewMode("final")}
                >
                  View Final Annotated Video
                </Button>
              )}
              {partialAvail && (
                <Button
                  type="button"
                  size="xs"
                  variant={viewMode === "partial" ? "default" : "outline"}
                  onClick={() => {
                    setViewMode("partial");
                    setCacheBust(Date.now());
                  }}
                >
                  View Processed Partial Video ({segments.length} seg)
                </Button>
              )}
              {segments.length > 0 && (
                <div className="flex items-center gap-1">
                  <Button
                    type="button"
                    size="xs"
                    variant={viewMode === "segment" ? "default" : "outline"}
                    onClick={() => setViewMode("segment")}
                  >
                    Segment
                  </Button>
                  <select
                    value={selectedSegment}
                    onChange={(e) => {
                      setSelectedSegment(Number(e.target.value));
                      setViewMode("segment");
                    }}
                    className="rounded border bg-background px-2 py-1 text-xs"
                    aria-label="Select finalized segment"
                  >
                    {segments.map((s) => (
                      <option key={s.segment_index} value={s.segment_index}>
                        Seg #{s.segment_index} (F{s.start_frame ?? "?"}-{s.end_frame ?? "?"}, {s.duration_seconds}s)
                      </option>
                    ))}
                  </select>
                </div>
              )}
            </div>

            <div className="flex flex-wrap items-center gap-1.5">
              <PlaybackSpeedControl
                value={playbackSpeed}
                onChange={(spd) => {
                  setPlaybackSpeed(spd);
                  syncVideoSpeed(videoRef.current, spd);
                }}
                label="Annotated Speed"
              />
              <Button type="button" size="xs" variant="outline" onClick={handleFullscreen}>
                <Maximize2 className="mr-1 h-3 w-3" /> Fullscreen
              </Button>
            </div>
          </div>
        )}

        {/* Video Player or Empty / Reconstruction Prompt */}
        {activeSrc ? (
          <div className="space-y-2">
            <video
              ref={videoRef}
              key={activeSrc}
              controls
              playsInline
              preload="metadata"
              src={activeSrc}
              onLoadedMetadata={(e) => syncVideoSpeed(e.currentTarget, playbackSpeed)}
              onCanPlay={(e) => syncVideoSpeed(e.currentTarget, playbackSpeed)}
              onPlay={(e) => syncVideoSpeed(e.currentTarget, playbackSpeed)}
              onTimeUpdate={(e) => setCurrentVideoTime(e.currentTarget.currentTime)}
              onSeeked={(e) => setCurrentVideoTime(e.currentTarget.currentTime)}
              onRateChange={(e) => {
                if (syncingSpeedRef.current) return;
                if (e.currentTarget.readyState >= 2) {
                  const actualRate = Number(e.currentTarget.playbackRate);
                  if (Number.isFinite(actualRate) && Math.abs(actualRate - playbackSpeed) > 0.001) {
                    setPlaybackSpeed(actualRate);
                  }
                }
              }}
              className={`${compact ? "max-h-96" : "aspect-video"} w-full rounded-md border bg-black`}
            />
            <div className="rounded border border-sky-200 bg-sky-50/70 px-2.5 py-1.5 text-[11px] text-sky-900 dark:border-sky-900/50 dark:bg-sky-950/30 dark:text-sky-200">
              <strong>Sampled Inference Video:</strong> Displays only frames actually processed by the detection model
              {segManifest?.sampling_label ? ` (${segManifest.sampling_label})` : ""}. Unsampled source frames are not claimed as model detections.
            </div>
            {overlays && overlays.frames.length > 0 && viewMode === "final" && (
              (() => {
                const matched =
                  overlays.frames.find(
                    (f) =>
                      currentVideoTime >= f.video_start_seconds &&
                      currentVideoTime <= f.video_end_seconds
                  ) ||
                  overlays.frames.reduce((best, cur) =>
                    Math.abs(cur.video_start_seconds - currentVideoTime) <
                    Math.abs(best.video_start_seconds - currentVideoTime)
                      ? cur
                      : best
                  );
                return (
                  <div className="space-y-2 rounded-md border bg-muted/20 p-2.5 text-xs">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <AnnotationLayerToggles
                        layers={layers}
                        onChange={setLayers}
                        title="Synchronized Telemetry Layers:"
                      />
                      <span className="font-mono text-[10px] text-muted-foreground">
                        Frame #{matched.global_frame_index} · {matched.playback_timestamp} ·{" "}
                        {matched.detections.length} pole(s)
                      </span>
                    </div>
                    <p className="text-[10px] text-muted-foreground">
                      Filters the synchronized timestamp telemetry table below; downloaded final MP4 keeps complete burned-in annotations.
                    </p>
                    {matched.detections.length > 0 ? (
                      <div className="overflow-x-auto rounded border bg-background">
                        <table className="w-full text-left font-mono text-[11px]">
                          <thead className="border-b bg-muted/40">
                            <tr>
                              {layers.ids && <th className="p-1.5">Pole / Asset</th>}
                              {layers.boxes && <th className="p-1.5">Box (px)</th>}
                              {layers.detectionConfidence && <th className="p-1.5">Det Conf</th>}
                              {layers.electrical && <th className="p-1.5">Category</th>}
                              {layers.material && <th className="p-1.5">Material</th>}
                            </tr>
                          </thead>
                          <tbody className="divide-y">
                            {matched.detections.map((d, idx) => (
                              <tr key={`${matched.sampled_index}-${d.track_id ?? idx}-${idx}`}>
                                {layers.ids && (
                                  <td className="p-1.5">
                                    {d.asset_id
                                      ? `${d.asset_id}${d.track_id !== null ? ` (T${String(d.track_id).padStart(3, "0")})` : ""}`
                                      : d.track_id !== null
                                        ? `Pole #${String(d.track_id).padStart(3, "0")}`
                                        : "Pole"}
                                  </td>
                                )}
                                {layers.boxes && (
                                  <td className="p-1.5 text-muted-foreground">
                                    [{d.bbox_out.join(", ")}]
                                  </td>
                                )}
                                {layers.detectionConfidence && (
                                  <td className="p-1.5">
                                    {formatConfidencePct(d.detection_confidence)}
                                  </td>
                                )}
                                {layers.electrical && (
                                  <td className="p-1.5">
                                    <span className="inline-flex items-center gap-1">
                                      <span
                                        className="inline-block h-2 w-2 rounded-full"
                                        style={{ backgroundColor: getCategoryHex(d.predicted_class) }}
                                      />
                                      <span>
                                        {d.category_label}
                                        {d.predicted_class && d.classification_confidence !== null
                                          ? ` (${formatConfidencePct(d.classification_confidence)})`
                                          : ""}
                                        {d.review_required ? " · Needs Review" : ""}
                                      </span>
                                    </span>
                                  </td>
                                )}
                                {layers.material && (
                                  <td className="p-1.5">
                                    {d.material_label}
                                    {d.pole_material && d.material_confidence !== null
                                      ? ` (${formatConfidencePct(d.material_confidence)})`
                                      : ""}
                                    {d.pole_material && !d.material_mapping_verified ? " (Unverified)" : ""}
                                  </td>
                                )}
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    ) : (
                      <div className="text-[11px] text-muted-foreground">
                        No pole detections in this video timestamp slice.
                      </div>
                    )}
                  </div>
                );
              })()
            )}
          </div>
        ) : (
          <div className="flex flex-col items-center justify-center gap-2 rounded-md border border-dashed bg-muted/20 p-6 text-center text-xs">
            <Video className="h-7 w-7 text-muted-foreground" />
            {activeJobRunning ? (
              <p className="max-w-md text-muted-foreground">
                Detection is running — progressive video segments finalize automatically every few processed frames and will appear here for immediate playback & partial download.
              </p>
            ) : readiness?.can_reconstruct ? (
              <>
                <p className="max-w-md text-muted-foreground">
                  {readiness.reason} ({readiness.detections_count} persisted detection records found).
                </p>
                <Button size="sm" onClick={() => void handleReconstruct()} disabled={reconstructing}>
                  <Sparkles className="mr-1.5 h-3.5 w-3.5" />
                  {reconstructing
                    ? "Generating Annotated MP4 from Artifacts..."
                    : "Generate Annotated Video from Existing Results"}
                </Button>
              </>
            ) : (
              <div className="flex max-w-md items-start gap-2 text-left text-muted-foreground">
                <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-amber-500" />
                <span>
                  {readiness?.reason ||
                    "Run Detection Only or Complete Automation to automatically generate progressive and final annotated inference videos."}
                </span>
              </div>
            )}
          </div>
        )}

        {/* Video Metadata Summary */}
        {(finalAvail || partialAvail) && (
          <div className="grid grid-cols-2 gap-2 rounded-md border bg-muted/20 p-2.5 text-[11px] sm:grid-cols-3 lg:grid-cols-6">
            <div>
              <span className="text-muted-foreground">Duration:</span>{" "}
              <strong className="font-mono">
                {durationSec !== undefined && durationSec !== null ? `${Number(durationSec).toFixed(1)}s` : "—"}
              </strong>
            </div>
            <div>
              <span className="text-muted-foreground">File Size:</span>{" "}
              <strong className="font-mono">{formatBytes(fileSize)}</strong>
            </div>
            <div>
              <span className="text-muted-foreground">Resolution:</span>{" "}
              <strong className="font-mono">
                {finalMeta?.resolution || segManifest?.resolution || "720p"}
              </strong>
            </div>
            <div>
              <span className="text-muted-foreground">Codec:</span>{" "}
              <strong className="font-mono">
                {finalMeta?.codec_name || "h264"} ({finalMeta?.pixel_format || "yuv420p"})
              </strong>
            </div>
            <div>
              <span className="text-muted-foreground">Sampled Frames:</span>{" "}
              <strong className="font-mono">
                {finalMeta?.sampled_frame_count ?? segManifest?.total_frames_written ?? "—"}
              </strong>
            </div>
            <div>
              <span className="text-muted-foreground">Finalized Segments:</span>{" "}
              <strong className="font-mono">{segments.length}</strong>
            </div>
          </div>
        )}
      </CardContent>
    </Card>
  );
}
