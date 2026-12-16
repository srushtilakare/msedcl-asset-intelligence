"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import { Download, Film, RefreshCw, Search, Video } from "lucide-react";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Button, buttonVariants } from "@/components/ui/button";
import { StatusBadge } from "@/components/shared/StatusBadge";
import { EmptyState } from "@/components/shared/EmptyState";
import { AnnotatedInferenceVideoCard } from "@/components/video/AnnotatedInferenceVideoCard";
import {
  PlaybackSpeedControl,
  applyVideoPlaybackSpeed,
} from "@/components/video/PlaybackSpeedControl";
import { processingService } from "@/services/processing-service";
import type { RecordingSessionInfo, SessionManifestResponse } from "@/types";

export function VideoTelemetryPanel({ surveyId }: { surveyId: string }) {
  const [manifest, setManifest] = useState<SessionManifestResponse | null>(null);
  const [selectedSessionId, setSelectedSessionId] = useState<string>("");
  const [usePreview, setUsePreview] = useState(false);
  const [generatingPreview, setGeneratingPreview] = useState(false);
  const [videoError, setVideoError] = useState<string | null>(null);
  const [playbackSpeed, setPlaybackSpeed] = useState(1);

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const syncingSpeedRef = useRef<boolean>(false);
  const [syncedFrame, setSyncedFrame] = useState<Record<string, unknown> | null>(null);
  const lastLookupMsRef = useRef<number>(-9999);

  const syncMergedSpeed = useCallback((el: HTMLVideoElement | null, spd: number) => {
    if (!el) return;
    syncingSpeedRef.current = true;
    applyVideoPlaybackSpeed(el, spd);
    window.setTimeout(() => {
      syncingSpeedRef.current = false;
    }, 0);
  }, []);

  useEffect(() => {
    syncMergedSpeed(videoRef.current, playbackSpeed);
  }, [playbackSpeed, selectedSessionId, usePreview, syncMergedSpeed]);

  // Master SRT paginated table
  const [teleRows, setTeleRows] = useState<Array<Record<string, unknown>>>([]);
  const [telePage, setTelePage] = useState(1);
  const [teleTotalPages, setTeleTotalPages] = useState(1);
  const [teleTotal, setTeleTotal] = useState(0);
  const [teleSearch, setTeleSearch] = useState("");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadSessions = useCallback(async () => {
    try {
      const res = await processingService.getSessions(surveyId);
      setManifest(res);
      setError(null);
      if (res.sessions.length > 0) {
        setSelectedSessionId((prev) =>
          prev && res.sessions.some((s) => s.session_id === prev)
            ? prev
            : res.sessions[0].session_id
        );
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load recording sessions.");
    } finally {
      setLoading(false);
    }
  }, [surveyId]);

  useEffect(() => {
    void Promise.resolve().then(() => loadSessions());
  }, [loadSessions]);

  const activeSession: RecordingSessionInfo | undefined = manifest?.sessions.find(
    (s) => s.session_id === selectedSessionId
  );

  const loadTelemetry = useCallback(async () => {
    if (!selectedSessionId) return;
    try {
      const res = await processingService.getSessionTelemetry(surveyId, selectedSessionId, {
        page: telePage,
        page_size: 25,
        search: teleSearch || undefined,
      });
      setTeleRows(res.items);
      setTeleTotalPages(res.total_pages);
      setTeleTotal(res.total);
    } catch {
      setTeleRows([]);
    }
  }, [surveyId, selectedSessionId, telePage, teleSearch]);

  useEffect(() => {
    void Promise.resolve().then(() => loadTelemetry());
  }, [loadTelemetry]);

  const lookupAtTimeMs = async (ms: number) => {
    if (!selectedSessionId) return;
    if (Math.abs(ms - lastLookupMsRef.current) < 120) return;
    lastLookupMsRef.current = ms;
    try {
      const rec = await processingService.lookupFrameTelemetry(surveyId, selectedSessionId, {
        timestamp_ms: ms,
      });
      setSyncedFrame(rec);
    } catch {
      // Ignore if mapping unavailable
    }
  };

  const handleGeneratePreview = async () => {
    if (!selectedSessionId) return;
    setGeneratingPreview(true);
    setVideoError(null);
    try {
      await processingService.generateBrowserPreview(surveyId, selectedSessionId);
      setUsePreview(true);
      await loadSessions();
    } catch (err) {
      setVideoError(err instanceof Error ? err.message : "Failed to generate H.264 browser preview.");
    } finally {
      setGeneratingPreview(false);
    }
  };

  if (loading) {
    return <p className="py-8 text-center text-xs text-muted-foreground">Loading sessions and telemetry...</p>;
  }

  if (!manifest || manifest.session_count === 0) {
    return (
      <EmptyState
        icon={Video}
        title="No prepared recording sessions yet"
        description="Run Preparation Only or Complete Automation first to generate merged video, master SRT, and frame synchronization artifacts."
      />
    );
  }

  const sync = activeSession?.sync_report;
  const mergeRep = activeSession?.merge_report as Record<string, unknown> | null | undefined;
  const matchRate =
    sync && sync.total_video_frames > 0
      ? ((sync.matched_frames / sync.total_video_frames) * 100).toFixed(2)
      : "—";

  const hasPlayableVideo = Boolean(
    activeSession?.merged_video_available ||
      (mergeRep?.mode === "logical_timeline" && activeSession?.clips.length === 1) ||
      (usePreview && activeSession?.preview_video_available)
  );

  return (
    <div className="space-y-4">
      <AnnotatedInferenceVideoCard surveyId={surveyId} />

      {error && (
        <div className="rounded-md border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700">
          {error}
        </div>
      )}

      {/* Session Selector */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border bg-card p-3">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-xs font-semibold">Recording Session:</span>
          <select
            value={selectedSessionId}
            onChange={(e) => {
              setSelectedSessionId(e.target.value);
              setUsePreview(false);
              setVideoError(null);
              setTelePage(1);
            }}
            className="rounded-md border bg-background px-2.5 py-1 text-xs font-medium"
          >
            {manifest.sessions.map((s) => (
              <option key={s.session_id} value={s.session_id}>
                {s.session_id} ({s.clips.length} clip(s), {s.total_duration_seconds.toFixed(1)}s)
              </option>
            ))}
          </select>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {(activeSession?.merged_video_available || activeSession?.merged_video_downloadable) && (
            <a
              href={processingService.getSessionArtifactDownloadUrl(
                surveyId,
                selectedSessionId,
                "merged_video"
              )}
              download
              className={buttonVariants({ size: "xs", variant: "outline" })}
            >
              <Download className="mr-1 h-3 w-3" /> Merged MP4
            </a>
          )}
          <a
            href={processingService.getSessionArtifactDownloadUrl(
              surveyId,
              selectedSessionId,
              "master_srt"
            )}
            download
            className={buttonVariants({ size: "xs", variant: "outline" })}
          >
            <Download className="mr-1 h-3 w-3" /> Master SRT
          </a>
          <a
            href={processingService.getSessionArtifactDownloadUrl(
              surveyId,
              selectedSessionId,
              "frame_mapping"
            )}
            download
            className={buttonVariants({ size: "xs", variant: "outline" })}
          >
            <Download className="mr-1 h-3 w-3" /> Frame Mapping
          </a>
          <a
            href={processingService.getSessionArtifactDownloadUrl(
              surveyId,
              selectedSessionId,
              "sync_report"
            )}
            download
            className={buttonVariants({ size: "xs", variant: "outline" })}
          >
            <Download className="mr-1 h-3 w-3" /> Sync Report
          </a>
        </div>
      </div>

      {/* Video Player + Live Authoritative Frame Telemetry */}
      <div className="grid gap-4 lg:grid-cols-3">
        <Card className="lg:col-span-2">
          <CardHeader className="flex flex-row flex-wrap items-center justify-between gap-2">
            <div>
              <CardTitle className="text-base">Merged Video Playback & Clip Boundaries</CardTitle>
              <CardDescription className="text-xs">
                {usePreview
                  ? "Viewing H.264 browser preview (non-authoritative copy; frame lookup still maps to authoritative timeline)."
                  : "HTTP Range streaming directly from authoritative video artifact."}
              </CardDescription>
            </div>
            <div className="flex flex-wrap items-center gap-1.5">
              <PlaybackSpeedControl
                value={playbackSpeed}
                onChange={(spd) => {
                  setPlaybackSpeed(spd);
                  syncMergedSpeed(videoRef.current, spd);
                }}
                label="Merged Speed"
              />
              {activeSession?.preview_video_available && (
                <Button
                  size="xs"
                  variant="outline"
                  onClick={() => setUsePreview((p) => !p)}
                >
                  {usePreview ? "Use Authoritative" : "Use H.264 Preview"}
                </Button>
              )}
              <Button
                size="xs"
                variant="outline"
                disabled={generatingPreview}
                onClick={() => void handleGeneratePreview()}
              >
                <Film className="mr-1 h-3 w-3" />
                {generatingPreview ? "Transcoding Preview..." : "Generate H.264 Preview"}
              </Button>
            </div>
          </CardHeader>
          <CardContent className="space-y-3">
            {hasPlayableVideo ? (
              <video
                ref={videoRef}
                key={`${selectedSessionId}-${usePreview}`}
                controls
                playsInline
                preload="metadata"
                src={processingService.getSessionVideoUrl(surveyId, selectedSessionId, usePreview)}
                onLoadedMetadata={(e) => syncMergedSpeed(e.currentTarget, playbackSpeed)}
                onCanPlay={(e) => syncMergedSpeed(e.currentTarget, playbackSpeed)}
                onPlay={(e) => syncMergedSpeed(e.currentTarget, playbackSpeed)}
                onRateChange={(e) => {
                  if (syncingSpeedRef.current) return;
                  if (e.currentTarget.readyState >= 2) {
                    const actualRate = Number(e.currentTarget.playbackRate);
                    if (Number.isFinite(actualRate) && Math.abs(actualRate - playbackSpeed) > 0.001) {
                      setPlaybackSpeed(actualRate);
                    }
                  }
                }}
                onTimeUpdate={(e) => {
                  const ms = e.currentTarget.currentTime * 1000.0;
                  void lookupAtTimeMs(ms);
                }}
                onSeeked={(e) => {
                  const ms = e.currentTarget.currentTime * 1000.0;
                  lastLookupMsRef.current = -9999;
                  void lookupAtTimeMs(ms);
                }}
                onError={() =>
                  setVideoError(
                    "Browser could not decode this video stream natively (common for 4K 10-bit HEVC). Click 'Generate H.264 Preview' or download the authoritative MP4."
                  )
                }
                className="aspect-video w-full rounded-md border bg-black"
              />
            ) : (
              <div className="flex aspect-video items-center justify-center rounded-md border bg-muted text-xs text-muted-foreground">
                No merged video file on disk (logical merge mode on multi-clip session). Run physical merge to preview video.
              </div>
            )}

            {videoError && (
              <div className="rounded border border-amber-300 bg-amber-50 px-3 py-2 text-xs text-amber-900">
                {videoError}
              </div>
            )}

            {/* Merge Verification Summary */}
            {mergeRep && (
              <div className="grid grid-cols-2 gap-2 rounded-md border bg-muted/20 p-2.5 text-[11px] sm:grid-cols-4">
                <div>
                  <span className="text-muted-foreground">Mode:</span>{" "}
                  <strong className="font-mono">{String(mergeRep.mode)}</strong>
                </div>
                <div>
                  <span className="text-muted-foreground">Clips:</span>{" "}
                  <strong>{String(mergeRep.source_clips_count)}</strong>
                </div>
                <div>
                  <span className="text-muted-foreground">Expected Frames:</span>{" "}
                  <strong>{String(mergeRep.expected_total_frames)}</strong>
                </div>
                <div>
                  <span className="text-muted-foreground">Verified Frames:</span>{" "}
                  <strong>{String(mergeRep.verified_frame_count ?? "logical")}</strong>
                </div>
              </div>
            )}
          </CardContent>
        </Card>

        {/* Live Authoritative Frame Telemetry + Sync Quality */}
        <div className="space-y-4">
          <Card>
            <CardHeader>
              <CardTitle className="text-sm">Synchronized Frame Readout</CardTitle>
              <CardDescription className="text-[11px]">
                Mapped via authoritative frame_mapping.jsonl on seek/playback
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-2 text-xs">
              {!syncedFrame ? (
                <p className="text-muted-foreground">
                  Play or seek the video to inspect synchronized telemetry at the current frame.
                </p>
              ) : (
                <div className="space-y-1.5 font-mono text-[11px]">
                  <div className="flex justify-between">
                    <span className="text-muted-foreground">Global Frame:</span>
                    <span>#{String(syncedFrame.global_frame_index)}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-muted-foreground">Source Frame:</span>
                    <span>
                      Clip {String(syncedFrame.source_clip_index)} / #{String(syncedFrame.source_frame_index)}
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-muted-foreground">Recording Time:</span>
                    <span>{String(syncedFrame.original_recording_timestamp || "—")}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-muted-foreground">Latitude / Lon:</span>
                    <span>
                      {syncedFrame.latitude !== null ? Number(syncedFrame.latitude).toFixed(6) : "—"},{" "}
                      {syncedFrame.longitude !== null ? Number(syncedFrame.longitude).toFixed(6) : "—"}
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-muted-foreground">Rel / Abs Alt:</span>
                    <span>
                      {String(syncedFrame.relative_altitude ?? "—")}m /{" "}
                      {String(syncedFrame.absolute_altitude ?? "—")}m
                    </span>
                  </div>
                  <div className="flex items-center justify-between">
                    <span className="text-muted-foreground">Sync Status:</span>
                    <StatusBadge status={String(syncedFrame.telemetry_match_status)} />
                  </div>
                </div>
              )}
            </CardContent>
          </Card>

          {sync && (
            <Card>
              <CardHeader>
                <CardTitle className="text-sm">Synchronization Quality</CardTitle>
                <CardDescription className="text-[11px]">
                  Packet PTS matching vs SRT intervals (not GPS pole accuracy)
                </CardDescription>
              </CardHeader>
              <CardContent className="space-y-1.5 text-xs">
                <div className="flex justify-between">
                  <span className="text-muted-foreground">Matched / Total Frames:</span>
                  <span className="font-semibold tabular-nums">
                    {sync.matched_frames} / {sync.total_video_frames} ({matchRate}%)
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-muted-foreground">Total SRT Entries:</span>
                  <span className="tabular-nums">{sync.total_srt_entries}</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-muted-foreground">Unmatched / Missing GPS:</span>
                  <span className="tabular-nums">
                    {sync.unmatched_frames} / {sync.missing_coordinate_frames}
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-muted-foreground">Interval Sync Error (Mean/Max):</span>
                  <span className="font-mono text-[11px]">
                    {sync.mean_sync_error_ms ?? "—"} / {sync.max_sync_error_ms ?? "—"} ms
                  </span>
                </div>
                {sync.max_start_delta_ms !== undefined && (
                  <div className="flex justify-between">
                    <span className="text-muted-foreground">PTS-to-SRT-Start Delta (Mean/Max):</span>
                    <span className="font-mono text-[11px]">
                      {sync.mean_start_delta_ms ?? "—"} / {sync.max_start_delta_ms ?? "—"} ms
                    </span>
                  </div>
                )}
                {sync.sync_error_definition && (
                  <p className="pt-1 text-[10px] leading-snug text-muted-foreground">
                    {sync.sync_error_definition}
                  </p>
                )}
              </CardContent>
            </Card>
          )}
        </div>
      </div>

      {/* Master SRT Paginated Viewer */}
      <Card>
        <CardHeader className="flex flex-row flex-wrap items-center justify-between gap-2">
          <div>
            <CardTitle className="text-base">Master SRT Telemetry Records ({teleTotal})</CardTitle>
            <CardDescription className="text-xs">
              Paginated telemetry entries preserving original GPS, altitude, and recording timestamps
            </CardDescription>
          </div>
          <div className="flex items-center gap-2">
            <div className="relative w-64">
              <Search className="absolute top-2 left-2.5 h-3.5 w-3.5 text-muted-foreground" />
              <input
                type="text"
                value={teleSearch}
                onChange={(e) => {
                  setTeleSearch(e.target.value);
                  setTelePage(1);
                }}
                placeholder="Search frame, timestamp, clip, GPS..."
                className="w-full rounded-md border bg-background py-1.5 pr-3 pl-8 text-xs"
              />
            </div>
            <Button size="xs" variant="outline" onClick={() => void loadTelemetry()}>
              <RefreshCw className="h-3 w-3" />
            </Button>
          </div>
        </CardHeader>
        <CardContent className="space-y-3">
          <div className="overflow-x-auto rounded-md border">
            <table className="w-full text-left text-xs">
              <thead className="border-b bg-muted/50 text-[11px] text-muted-foreground uppercase">
                <tr>
                  <th className="p-2 font-semibold">Sub #</th>
                  <th className="p-2 font-semibold">Global Frame</th>
                  <th className="p-2 font-semibold">Playback Window</th>
                  <th className="p-2 font-semibold">Recording Time</th>
                  <th className="p-2 font-semibold">Lat / Lon</th>
                  <th className="p-2 font-semibold">Rel / Abs Alt</th>
                  <th className="p-2 font-semibold">Focal / ISO</th>
                </tr>
              </thead>
              <tbody className="divide-y font-mono text-[11px]">
                {teleRows.map((row) => (
                  <tr key={String(row.global_subtitle_index)} className="hover:bg-muted/30">
                    <td className="p-2">{String(row.global_subtitle_index)}</td>
                    <td className="p-2">{String(row.global_frame_index)}</td>
                    <td className="p-2">
                      {String(row.global_start_timestamp)} → {String(row.global_end_timestamp)}
                    </td>
                    <td className="p-2">{String(row.original_recording_timestamp || "—")}</td>
                    <td className="p-2">
                      {row.latitude !== null ? Number(row.latitude).toFixed(6) : "—"},{" "}
                      {row.longitude !== null ? Number(row.longitude).toFixed(6) : "—"}
                    </td>
                    <td className="p-2">
                      {String(row.relative_altitude ?? "—")}m / {String(row.absolute_altitude ?? "—")}m
                    </td>
                    <td className="p-2">
                      {String(row.focal_length ?? "—")}mm · ISO {String(row.iso ?? "—")}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="flex items-center justify-between text-xs text-muted-foreground">
            <span>
              Page {telePage} of {teleTotalPages}
            </span>
            <div className="flex gap-1.5">
              <Button
                size="xs"
                variant="outline"
                disabled={telePage <= 1}
                onClick={() => setTelePage((p) => p - 1)}
              >
                Previous
              </Button>
              <Button
                size="xs"
                variant="outline"
                disabled={telePage >= teleTotalPages}
                onClick={() => setTelePage((p) => p + 1)}
              >
                Next
              </Button>
            </div>
          </div>
        </CardContent>
      </Card>
    </div>
  );
}
