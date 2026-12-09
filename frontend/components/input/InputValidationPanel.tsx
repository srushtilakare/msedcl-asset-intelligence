"use client";

import React, { useCallback, useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  ChevronDown,
  ChevronRight,
  Download,
  FolderOpen,
  RefreshCw,
  Search,
} from "lucide-react";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { StatusBadge } from "@/components/shared/StatusBadge";
import { EmptyState } from "@/components/shared/EmptyState";
import { FolderBrowserDialog } from "./FolderBrowserDialog";
import { processingService } from "@/services/processing-service";
import type {
  ImageProcessingMode,
  InputType,
  InputValidationManifest,
  MultiViewPreviewResponse,
  ScannedImageItem,
  SessionManifestResponse,
  VideoSrtPairItem,
} from "@/types";

export function InputValidationPanel({
  surveyId,
  initialFolder,
  initialInputType,
  initialImageMode,
  initialRecursiveScan,
  onFolderUpdated,
}: {
  surveyId: string;
  initialFolder: string | null;
  initialInputType?: InputType;
  initialImageMode?: ImageProcessingMode | null;
  initialRecursiveScan?: boolean;
  onFolderUpdated?: () => void;
}) {
  const [folderInput, setFolderInput] = useState(initialFolder || "");
  const [inputType, setInputType] = useState<InputType>(initialInputType || "video_srt");
  const [imageMode, setImageMode] = useState<ImageProcessingMode>(
    initialImageMode || "individual_pole_images"
  );
  const [recursiveScan, setRecursiveScan] = useState<boolean>(initialRecursiveScan ?? true);
  const [browseOpen, setBrowseOpen] = useState(false);
  const [manifest, setManifest] = useState<InputValidationManifest | null>(null);
  const [sessions, setSessions] = useState<SessionManifestResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [scanning, setScanning] = useState(false);
  const [previewingMv, setPreviewingMv] = useState(false);
  const [mvPreview, setMvPreview] = useState<MultiViewPreviewResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [infoMsg, setInfoMsg] = useState<string | null>(null);

  const [search, setSearch] = useState("");
  const [sortAsc, setSortAsc] = useState(true);
  const [page, setPage] = useState(1);
  const [expandedId, setExpandedId] = useState<number | null>(null);
  const pageSize = 15;

  useEffect(() => {
    void Promise.resolve().then(() => setFolderInput(initialFolder || ""));
  }, [initialFolder]);

  useEffect(() => {
    if (initialInputType) {
      void Promise.resolve().then(() => setInputType(initialInputType));
    }
  }, [initialInputType]);

  useEffect(() => {
    if (initialImageMode) {
      void Promise.resolve().then(() => setImageMode(initialImageMode));
    }
  }, [initialImageMode]);

  const loadExisting = useCallback(async () => {
    try {
      const [m, s] = await Promise.allSettled([
        processingService.getInputValidation(surveyId),
        processingService.getSessions(surveyId),
      ]);
      if (m.status === "fulfilled") setManifest(m.value);
      if (s.status === "fulfilled") setSessions(s.value);
    } finally {
      setLoading(false);
    }
  }, [surveyId]);

  useEffect(() => {
    void Promise.resolve().then(() => loadExisting());
  }, [loadExisting]);

  const handleRegisterAndScan = async (targetPath?: string) => {
    const pathToUse = (targetPath ?? folderInput).trim();
    if (!pathToUse) {
      setError("Enter or browse an absolute local survey folder path.");
      return;
    }
    setScanning(true);
    setError(null);
    setInfoMsg(null);
    try {
      const updated = await processingService.registerInputFolder(surveyId, pathToUse, {
        input_type: inputType,
        image_processing_mode: inputType === "geotagged_images" ? imageMode : undefined,
        recursive_scan: recursiveScan,
      });
      setFolderInput(updated.source_folder || pathToUse);
      const scanRes = await processingService.scanInputFolder(
        surveyId,
        inputType === "geotagged_images"
          ? { recursive: recursiveScan, image_processing_mode: imageMode }
          : undefined
      );
      setManifest(scanRes);
      if (scanRes.input_type === "geotagged_images") {
        setInfoMsg(
          `Image folder scanned: ${scanRes.summary.valid_images ?? 0} valid image(s), ${scanRes.summary.images_with_gps ?? 0} with GPS, status=${scanRes.status}.`
        );
      } else {
        setInfoMsg(
          `Folder registered and scanned: ${scanRes.summary.matched_pairs ?? 0} matched pair(s), status=${scanRes.status}.`
        );
      }
      onFolderUpdated?.();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Folder registration or scan failed.");
    } finally {
      setScanning(false);
    }
  };

  const handleRescan = async () => {
    setScanning(true);
    setError(null);
    setInfoMsg(null);
    try {
      const scanRes = await processingService.scanInputFolder(
        surveyId,
        inputType === "geotagged_images"
          ? { recursive: recursiveScan, image_processing_mode: imageMode }
          : undefined
      );
      setManifest(scanRes);
      if (scanRes.input_type === "geotagged_images") {
        setInfoMsg(`Re-scan completed: ${scanRes.summary.valid_images ?? 0} valid image(s).`);
      } else {
        setInfoMsg(`Re-scan completed: ${scanRes.summary.matched_pairs ?? 0} matched pair(s).`);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Scan failed.");
    } finally {
      setScanning(false);
    }
  };

  const handlePreviewMultiView = async () => {
    setPreviewingMv(true);
    setError(null);
    try {
      const res = await processingService.previewMultiViewGrouping(surveyId, {
        recursive: recursiveScan,
      });
      setMvPreview(res);
      setInfoMsg(
        `Multi-view grouping preview ready: ${res.summary.proposed_pole_groups ?? 0} group(s) (${res.summary.complete_groups ?? 0} complete, ${res.summary.incomplete_groups ?? 0} incomplete) without running AI inference.`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to preview multi-view grouping.");
    } finally {
      setPreviewingMv(false);
    }
  };

  const downloadManifest = () => {
    if (!manifest) return;
    const blob = new Blob([JSON.stringify(manifest, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `input_manifest_${surveyId.slice(0, 8)}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const filteredPairs = useMemo(() => {
    const raw = manifest?.pairs || [];
    const q = search.trim().toLowerCase();
    const list = q
      ? raw.filter(
          (p) =>
            p.filename.toLowerCase().includes(q) ||
            (p.recording_timestamp || "").toLowerCase().includes(q)
        )
      : [...raw];
    list.sort((a, b) => (sortAsc ? a.pair_id - b.pair_id : b.pair_id - a.pair_id));
    return list;
  }, [manifest, search, sortAsc]);

  const totalPages = Math.max(1, Math.ceil(filteredPairs.length / pageSize));
  const pagedPairs: VideoSrtPairItem[] = filteredPairs.slice(
    (page - 1) * pageSize,
    page * pageSize
  );

  const filteredImages = useMemo(() => {
    const raw = manifest?.images || [];
    const q = search.trim().toLowerCase();
    return q
      ? raw.filter(
          (im) =>
            im.filename.toLowerCase().includes(q) ||
            (im.capture_timestamp || "").toLowerCase().includes(q)
        )
      : raw;
  }, [manifest, search]);

  const isImageManifest =
    manifest?.input_type === "geotagged_images" || inputType === "geotagged_images";

  return (
    <div className="space-y-4">
      <Card>
        <CardHeader>
          <CardTitle className="text-base">
            {inputType === "geotagged_images"
              ? "Geotagged Pole Image Folder"
              : "Drone Survey Input Folder"}
          </CardTitle>
          <CardDescription className="text-xs">
            {inputType === "geotagged_images"
              ? "Select or enter the local folder containing geotagged electrical pole images (.JPG/.JPEG/.PNG/.TIFF). Original images are never modified."
              : "Select or enter the local folder containing original DJI drone videos (.MP4/.MOV) and sidecar .SRT telemetry files. Original files are never modified or duplicated."}
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-3">
          <div className="flex flex-wrap items-center gap-3 rounded-md border bg-muted/20 p-2.5 text-xs">
            <span className="font-semibold">Input Source Type:</span>
            <label className="inline-flex items-center gap-1.5">
              <input
                type="radio"
                name={`inputType-${surveyId}`}
                checked={inputType === "video_srt"}
                onChange={() => setInputType("video_srt")}
              />
              Video + SRT Processing
            </label>
            <label className="inline-flex items-center gap-1.5">
              <input
                type="radio"
                name={`inputType-${surveyId}`}
                checked={inputType === "geotagged_images"}
                onChange={() => setInputType("geotagged_images")}
              />
              Geotagged Image Processing
            </label>
            {inputType === "geotagged_images" && (
              <>
                <select
                  value={imageMode}
                  onChange={(e) => setImageMode(e.target.value as ImageProcessingMode)}
                  className="rounded border bg-background px-2 py-1 text-xs"
                >
                  <option value="individual_pole_images">Individual Pole Images (Default)</option>
                  <option value="original_scene_images">Original Scene Images (Detect Poles)</option>
                  <option value="multi_view_dji_images">DJI Multi-View Pole Images</option>
                </select>
                <label className="inline-flex items-center gap-1.5">
                  <input
                    type="checkbox"
                    checked={recursiveScan}
                    onChange={(e) => setRecursiveScan(e.target.checked)}
                  />
                  Recursive Scan
                </label>
              </>
            )}
          </div>

          <div className="flex flex-wrap gap-2">
            <input
              type="text"
              value={folderInput}
              onChange={(e) => setFolderInput(e.target.value)}
              placeholder="e.g., D:\DroneSurvey\HT or data\raw\Video"
              className="min-w-64 flex-1 rounded-md border bg-background px-3 py-1.5 font-mono text-xs focus:ring-2 focus:ring-ring focus:outline-none"
            />
            <Button
              type="button"
              size="sm"
              variant="outline"
              onClick={() => setBrowseOpen(true)}
            >
              <FolderOpen className="mr-1.5 h-3.5 w-3.5" /> Browse Folder
            </Button>
            <Button
              type="button"
              size="sm"
              onClick={() => void handleRegisterAndScan()}
              disabled={scanning}
            >
              {scanning ? "Scanning..." : "Register & Scan"}
            </Button>
            {manifest && (
              <Button
                type="button"
                size="sm"
                variant="outline"
                onClick={() => void handleRescan()}
                disabled={scanning}
              >
                <RefreshCw className={`mr-1.5 h-3.5 w-3.5 ${scanning ? "animate-spin" : ""}`} />
                Re-scan
              </Button>
            )}
          </div>

          {error && (
            <div className="rounded-md border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700">
              {error}
            </div>
          )}
          {infoMsg && (
            <div className="rounded-md border border-emerald-200 bg-emerald-50 px-3 py-2 text-xs text-emerald-800">
              {infoMsg}
            </div>
          )}
        </CardContent>
      </Card>

      <FolderBrowserDialog
        open={browseOpen}
        initialPath={folderInput || undefined}
        onClose={() => setBrowseOpen(false)}
        onSelect={(selected) => {
          setFolderInput(selected);
          void handleRegisterAndScan(selected);
        }}
      />

      {loading ? (
        <p className="py-6 text-center text-xs text-muted-foreground">Loading validation manifest...</p>
      ) : !manifest ? (
        <EmptyState
          icon={FolderOpen}
          title="No input scan run yet"
          description="Register and scan a drone survey folder above to inspect video-SRT pairing and validation results."
        />
      ) : isImageManifest && manifest.input_type === "geotagged_images" ? (
        <Card>
          <CardHeader className="flex flex-row flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <CardTitle className="text-base">Image Input Validation Summary</CardTitle>
              <StatusBadge status={manifest.status} />
            </div>
            <div className="flex items-center gap-1.5">
              {imageMode === "multi_view_dji_images" && (
                <Button size="xs" variant="outline" onClick={() => void handlePreviewMultiView()} disabled={previewingMv}>
                  {previewingMv ? "Previewing Groups..." : "Preview Grouping (Metadata-Only)"}
                </Button>
              )}
              <Button size="xs" variant="outline" onClick={downloadManifest}>
                <Download className="mr-1 h-3 w-3" /> Download Manifest
              </Button>
            </div>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-5 lg:grid-cols-10">
              <div className="rounded border p-2.5">
                <div className="text-[10px] text-muted-foreground uppercase">Total Images</div>
                <div className="text-lg font-bold tabular-nums">{manifest.summary.total_images_found ?? 0}</div>
              </div>
              <div className="rounded border p-2.5">
                <div className="text-[10px] text-muted-foreground uppercase">Valid Images</div>
                <div className="text-lg font-bold text-emerald-700 tabular-nums">{manifest.summary.valid_images ?? 0}</div>
              </div>
              <div className="rounded border p-2.5">
                <div className="text-[10px] text-muted-foreground uppercase">Invalid Images</div>
                <div className="text-lg font-bold tabular-nums">{manifest.summary.invalid_images ?? 0}</div>
              </div>
              <div className="rounded border p-2.5">
                <div className="text-[10px] text-muted-foreground uppercase">With GPS</div>
                <div className="text-lg font-bold text-emerald-700 tabular-nums">{manifest.summary.images_with_gps ?? 0}</div>
              </div>
              <div className="rounded border p-2.5">
                <div className="text-[10px] text-muted-foreground uppercase">Without GPS</div>
                <div className="text-lg font-bold text-amber-700 tabular-nums">{manifest.summary.images_without_gps ?? 0}</div>
              </div>
              <div className="rounded border p-2.5">
                <div className="text-[10px] text-muted-foreground uppercase">GPS Conflicts</div>
                <div className="text-lg font-bold tabular-nums">{manifest.summary.conflicting_metadata ?? 0}</div>
              </div>
              <div className="rounded border p-2.5">
                <div className="text-[10px] text-muted-foreground uppercase">Exact Dups</div>
                <div className="text-lg font-bold tabular-nums">{manifest.summary.exact_duplicates ?? 0}</div>
              </div>
              <div className="rounded border p-2.5">
                <div className="text-[10px] text-muted-foreground uppercase">Dup Groups</div>
                <div className="text-lg font-bold tabular-nums">{manifest.summary.possible_duplicate_groups ?? 0}</div>
              </div>
              <div className="rounded border p-2.5">
                <div className="text-[10px] text-muted-foreground uppercase">DJI Meta</div>
                <div className="text-lg font-bold text-sky-700 tabular-nums">{manifest.summary.images_with_dji_metadata ?? 0}</div>
              </div>
              <div className="rounded border p-2.5">
                <div className="text-[10px] text-muted-foreground uppercase">Top Pitch</div>
                <div className="text-lg font-bold text-sky-700 tabular-nums">{manifest.summary.top_view_pitch_candidates ?? 0}</div>
              </div>
            </div>

            {mvPreview && (
              <div className="space-y-2 rounded-md border bg-sky-50/40 p-3 text-xs dark:bg-sky-950/20">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <strong>Multi-View Grouping Preview (Metadata-Only Before AI Inference)</strong>
                  <span className="font-mono text-[11px] text-muted-foreground">
                    Groups: {mvPreview.summary.proposed_pole_groups ?? 0} · Complete: {mvPreview.summary.complete_groups ?? 0} · Incomplete: {mvPreview.summary.incomplete_groups ?? 0} · Ambiguous: {mvPreview.summary.ambiguous_groups ?? 0} · Unmatched: {mvPreview.summary.unmatched_images_count ?? 0}
                  </span>
                </div>
                <div className="max-h-48 overflow-auto rounded border bg-background">
                  <table className="w-full text-left text-[11px]">
                    <thead className="border-b bg-muted text-muted-foreground uppercase">
                      <tr>
                        <th className="p-1.5">Group</th>
                        <th className="p-1.5">Status</th>
                        <th className="p-1.5">Full View</th>
                        <th className="p-1.5">Top View</th>
                        <th className="p-1.5">Front View</th>
                        <th className="p-1.5">Top GPS</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y font-mono">
                      {mvPreview.groups.map((g) => (
                        <tr key={g.group_id}>
                          <td className="p-1.5">{g.group_id}</td>
                          <td className="p-1.5">{g.association_status}</td>
                          <td className="p-1.5">{g.full_view_filename || "Missing"}</td>
                          <td className="p-1.5">{g.top_view_filename || "Missing"}</td>
                          <td className="p-1.5">{g.front_view_filename || "Missing"}</td>
                          <td className="p-1.5">
                            {g.latitude !== null && g.longitude !== null
                              ? `${g.latitude.toFixed(6)}, ${g.longitude.toFixed(6)}`
                              : "Blank"}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}

            <div className="relative w-64">
              <Search className="absolute top-2 left-2.5 h-3.5 w-3.5 text-muted-foreground" />
              <input
                type="text"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="Filter images by filename..."
                className="w-full rounded-md border bg-background py-1.5 pr-3 pl-8 text-xs"
              />
            </div>

            <div className="max-h-96 overflow-auto rounded-md border">
              <table className="w-full text-left text-xs">
                <thead className="sticky top-0 border-b bg-muted text-[11px] text-muted-foreground uppercase">
                  <tr>
                    <th className="p-2 font-semibold">#</th>
                    <th className="p-2 font-semibold">Filename</th>
                    <th className="p-2 font-semibold">Dimensions</th>
                    <th className="p-2 font-semibold">Latitude, Longitude</th>
                    <th className="p-2 font-semibold">GPS Source</th>
                    <th className="p-2 font-semibold">Capture Time</th>
                    <th className="p-2 font-semibold">Flags</th>
                  </tr>
                </thead>
                <tbody className="divide-y">
                  {filteredImages.map((im: ScannedImageItem) => (
                    <tr key={im.file_path} className="hover:bg-muted/30">
                      <td className="p-2 font-mono">{im.image_index}</td>
                      <td className="p-2 font-medium" title={im.file_path}>{im.filename}</td>
                      <td className="p-2 font-mono">{im.width}×{im.height}</td>
                      <td className="p-2 font-mono text-[11px]">
                        {im.latitude !== null && im.longitude !== null
                          ? `${im.latitude.toFixed(8)}, ${im.longitude.toFixed(8)}`
                          : "Missing GPS"}
                      </td>
                      <td className="p-2 font-mono text-[11px]">{im.coordinate_source}</td>
                      <td className="p-2 font-mono text-[11px]">{im.capture_timestamp || "—"}</td>
                      <td className="p-2 text-[11px]">
                        {im.gps_conflict && <span className="mr-1 rounded bg-red-100 px-1.5 py-0.5 text-red-800">GPS Conflict</span>}
                        {im.is_exact_file_duplicate && <span className="mr-1 rounded bg-amber-100 px-1.5 py-0.5 text-amber-800">Exact Dup</span>}
                        {!im.gps_conflict && !im.is_exact_file_duplicate && (im.has_valid_gps ? "OK" : "Manual GPS")}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </CardContent>
        </Card>
      ) : (
        <>
          {/* Validation Summary Cards */}
          <Card>
            <CardHeader className="flex flex-row flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <CardTitle className="text-base">Validation Summary</CardTitle>
                <StatusBadge status={manifest.status} />
              </div>
              <Button size="xs" variant="outline" onClick={downloadManifest}>
                <Download className="mr-1 h-3 w-3" /> Download Manifest
              </Button>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4 lg:grid-cols-6">
                <div className="rounded border p-2.5">
                  <div className="text-[10px] text-muted-foreground uppercase">Videos</div>
                  <div className="text-lg font-bold tabular-nums">{manifest.summary.total_videos ?? 0}</div>
                </div>
                <div className="rounded border p-2.5">
                  <div className="text-[10px] text-muted-foreground uppercase">SRTs</div>
                  <div className="text-lg font-bold tabular-nums">{manifest.summary.total_srts ?? 0}</div>
                </div>
                <div className="rounded border p-2.5">
                  <div className="text-[10px] text-muted-foreground uppercase">Matched Pairs</div>
                  <div className="text-lg font-bold text-emerald-700 tabular-nums">
                    {manifest.summary.matched_pairs ?? 0}
                  </div>
                </div>
                <div className="rounded border p-2.5">
                  <div className="text-[10px] text-muted-foreground uppercase">Missing SRT / Vid</div>
                  <div className="text-lg font-bold tabular-nums">
                    {manifest.summary.missing_srt ?? 0} / {manifest.summary.missing_video ?? 0}
                  </div>
                </div>
                <div className="rounded border p-2.5">
                  <div className="text-[10px] text-muted-foreground uppercase">Dup / Empty</div>
                  <div className="text-lg font-bold tabular-nums">
                    {manifest.summary.duplicate_groups ?? 0} / {manifest.summary.empty_files ?? 0}
                  </div>
                </div>
                <div className="rounded border p-2.5">
                  <div className="text-[10px] text-muted-foreground uppercase">Total Size</div>
                  <div className="text-lg font-bold tabular-nums">
                    {manifest.summary.total_video_size_mb ?? 0} MB
                  </div>
                </div>
              </div>

              {manifest.status === "invalid" && manifest.issues && (
                <div className="flex items-start gap-2 rounded-md border border-red-300 bg-red-50 p-3 text-xs text-red-800">
                  <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-red-600" />
                  <div>
                    <div className="font-semibold">Critical Input Validation Failures</div>
                    <p className="mt-0.5">
                      Processing is blocked until missing, duplicate, ambiguous, or empty files are resolved:
                      {" "}Missing SRT ({manifest.issues.missing_srt.length}), Missing Video ({manifest.issues.missing_video.length}), Duplicates ({manifest.issues.duplicates.length}), Empty ({manifest.issues.empty_files.length}).
                    </p>
                  </div>
                </div>
              )}

              {/* Pair Table */}
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="relative w-64">
                  <Search className="absolute top-2 left-2.5 h-3.5 w-3.5 text-muted-foreground" />
                  <input
                    type="text"
                    value={search}
                    onChange={(e) => {
                      setSearch(e.target.value);
                      setPage(1);
                    }}
                    placeholder="Filter pairs by filename or time..."
                    className="w-full rounded-md border bg-background py-1.5 pr-3 pl-8 text-xs"
                  />
                </div>
                <Button size="xs" variant="outline" onClick={() => setSortAsc((s) => !s)}>
                  Sort Pair ID {sortAsc ? "↑" : "↓"}
                </Button>
              </div>

              <div className="overflow-x-auto rounded-md border">
                <table className="w-full text-left text-xs">
                  <thead className="border-b bg-muted/50 text-[11px] text-muted-foreground uppercase">
                    <tr>
                      <th className="p-2 font-semibold">Pair</th>
                      <th className="p-2 font-semibold">Video / SRT</th>
                      <th className="p-2 font-semibold">Size</th>
                      <th className="p-2 font-semibold">Duration / FPS</th>
                      <th className="p-2 font-semibold">Frames / SRT</th>
                      <th className="p-2 font-semibold">Recording Time</th>
                      <th className="p-2 font-semibold">Status</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y">
                    {pagedPairs.map((pair) => {
                      const isExp = expandedId === pair.pair_id;
                      return (
                        <React.Fragment key={pair.pair_id}>
                          <tr
                            className="cursor-pointer hover:bg-muted/40"
                            onClick={() => setExpandedId(isExp ? null : pair.pair_id)}
                          >
                            <td className="p-2 font-mono">
                              <span className="inline-flex items-center gap-1">
                                {isExp ? <ChevronDown className="h-3 w-3" /> : <ChevronRight className="h-3 w-3" />}
                                #{pair.pair_id}
                              </span>
                            </td>
                            <td className="p-2 font-medium">{pair.filename}</td>
                            <td className="p-2 tabular-nums">
                              {pair.video_size_mb} MB / {pair.srt_size_kb} KB
                            </td>
                            <td className="p-2 tabular-nums">
                              {pair.duration_seconds ? `${pair.duration_seconds.toFixed(2)}s` : "—"} ·{" "}
                              {pair.fps || "—"}
                            </td>
                            <td className="p-2 tabular-nums">
                              {pair.frame_count ?? "—"} / {pair.srt_entry_count ?? "—"}
                            </td>
                            <td className="p-2 font-mono text-[11px]">
                              {pair.recording_timestamp || "Unknown"}
                            </td>
                            <td className="p-2">
                              <StatusBadge
                                status={
                                  pair.recording_timestamp
                                    ? pair.srt_status || "valid"
                                    : "requires_review"
                                }
                              />
                            </td>
                          </tr>
                          {isExp && (
                            <tr className="bg-muted/20">
                              <td colSpan={7} className="p-3 font-mono text-[11px] text-muted-foreground">
                                <div>Video: {pair.video_path}</div>
                                <div>SRT: {pair.srt_path}</div>
                                <div>
                                  Resolution: {pair.resolution || "Run preparation to probe"} · Codec:{" "}
                                  {pair.codec_name || "—"}
                                </div>
                              </td>
                            </tr>
                          )}
                        </React.Fragment>
                      );
                    })}
                  </tbody>
                </table>
              </div>

              {totalPages > 1 && (
                <div className="flex items-center justify-between text-xs text-muted-foreground">
                  <span>
                    Page {page} of {totalPages} ({filteredPairs.length} pairs)
                  </span>
                  <div className="flex gap-1.5">
                    <Button
                      size="xs"
                      variant="outline"
                      disabled={page <= 1}
                      onClick={() => setPage((p) => p - 1)}
                    >
                      Previous
                    </Button>
                    <Button
                      size="xs"
                      variant="outline"
                      disabled={page >= totalPages}
                      onClick={() => setPage((p) => p + 1)}
                    >
                      Next
                    </Button>
                  </div>
                </div>
              )}
            </CardContent>
          </Card>

          {/* Recording Sessions Visualization */}
          {sessions && sessions.session_count > 0 && (
            <Card>
              <CardHeader>
                <CardTitle className="text-base">
                  Identified Recording Sessions ({sessions.session_count})
                </CardTitle>
                <CardDescription className="text-xs">
                  Contiguous, compatible recordings are grouped into a single timeline; unrelated flights are separated into distinct sessions under this survey run.
                </CardDescription>
              </CardHeader>
              <CardContent className="space-y-3">
                {sessions.sessions.map((sess) => (
                  <div key={sess.session_id} className="rounded-lg border p-3">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-2">
                        <span className="font-mono text-sm font-semibold">{sess.session_id}</span>
                        <StatusBadge
                          status={sess.stream_copy_compatible ? "valid" : "requires_review"}
                        />
                      </div>
                      <span className="text-xs text-muted-foreground tabular-nums">
                        {sess.clips.length} clip(s) · {sess.total_duration_seconds.toFixed(2)}s ·{" "}
                        {sess.total_frames} frames
                      </span>
                    </div>
                    <div className="mt-1 text-[11px] text-muted-foreground">
                      Window: {sess.start_time || "—"} → {sess.end_time || "—"}
                    </div>
                    <div className="mt-2 flex flex-wrap gap-1.5">
                      {sess.clips.map((c) => (
                        <span
                          key={c.clip_index}
                          className="rounded border bg-secondary px-2 py-0.5 font-mono text-[10px]"
                        >
                          #{c.clip_index}: {c.filename} ({c.resolution || "?"}, {c.r_frame_rate || "?"})
                        </span>
                      ))}
                    </div>
                    {sess.grouping_decisions?.length > 0 && (
                      <div className="mt-2 text-[11px] text-muted-foreground">
                        Grouping rationale:{" "}
                        {sess.grouping_decisions
                          .map((d) => `${String(d.action)}: ${Array.isArray(d.reasons) ? d.reasons.join(" ") : ""}`)
                          .join(" | ")}
                      </div>
                    )}
                  </div>
                ))}
              </CardContent>
            </Card>
          )}
        </>
      )}
    </div>
  );
}
