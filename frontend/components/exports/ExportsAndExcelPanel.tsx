"use client";

import React, { useCallback, useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import { Download, FileSpreadsheet, RefreshCw } from "lucide-react";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { StatusBadge } from "@/components/shared/StatusBadge";
import { CoordinatePlot, type CoordinatePoint } from "@/components/shared/CoordinatePlot";
import { AnnotatedInferenceVideoCard } from "@/components/video/AnnotatedInferenceVideoCard";
import { resolveApiUrl } from "@/services/api";
import { exportService } from "@/services/export-service";
import { assetService } from "@/services/asset-service";
import type { PhysicalAssetSummary } from "@/types";

export function ExportsAndExcelPanel({ surveyId }: { surveyId: string }) {
  const router = useRouter();
  const [preview, setPreview] = useState<{
    workbook_exists: boolean;
    workbook_size_bytes: number;
    sheets: string[];
    columns: Array<{ key: string; header: string }>;
    total_rows: number;
    review_required_rows: number;
    rows: Array<Record<string, unknown>>;
  } | null>(null);
  const [artifacts, setArtifacts] = useState<
    Array<{
      name: string;
      category: string;
      session_id: string | null;
      available: boolean;
      file_size_bytes: number;
      download_url: string | null;
    }>
  >([]);
  const [assets, setAssets] = useState<PhysicalAssetSummary[]>([]);
  const [regenerating, setRegenerating] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [msg, setMsg] = useState<string | null>(null);

  const load = useCallback(async () => {
    try {
      const [prev, arts, aList] = await Promise.all([
        exportService.getExcelPreview(surveyId),
        exportService.listAllArtifacts(surveyId),
        assetService.listSurveyAssets(surveyId),
      ]);
      setPreview(prev);
      setArtifacts(arts.artifacts);
      setAssets(aList);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load exports.");
    }
  }, [surveyId]);

  useEffect(() => {
    void Promise.resolve().then(() => load());
  }, [load]);

  const handleRegenerate = async () => {
    setRegenerating(true);
    setError(null);
    setMsg(null);
    try {
      await exportService.regenerateExports(surveyId);
      setMsg("Excel workbook and GIS exports regenerated from current verified/reviewed asset records.");
      await load();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to regenerate exports.");
    } finally {
      setRegenerating(false);
    }
  };

  const gisPoints: CoordinatePoint[] = assets
    .filter((a) => a.latitude !== null && a.longitude !== null)
    .map((a) => ({
      id: a.id,
      label: a.asset_code,
      latitude: Number(a.latitude),
      longitude: Number(a.longitude),
      category: String(a.predicted_class || "11kv_pole"),
      status: String(a.coordinate_status),
    }));

  return (
    <div className="space-y-4">
      {error && (
        <div className="rounded-md border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700">
          {error}
        </div>
      )}
      {msg && (
        <div className="rounded-md border border-emerald-200 bg-emerald-50 px-3 py-2 text-xs text-emerald-800">
          {msg}
        </div>
      )}

      {/* Annotated Inference Video Playback & Download */}
      <AnnotatedInferenceVideoCard surveyId={surveyId} compact />

      {/* Excel Workbook Control & Preview */}
      <Card>
        <CardHeader className="flex flex-row flex-wrap items-center justify-between gap-3">
          <div>
            <div className="flex items-center gap-2">
              <CardTitle className="text-base">Excel Asset Inventory Workbook</CardTitle>
              <StatusBadge status={preview?.workbook_exists ? "completed" : "unavailable"} />
            </div>
            <CardDescription className="text-xs">
              Sheets: {preview?.sheets.join(" · ") || "—"} | {preview?.total_rows ?? 0} unique asset row(s) ({preview?.review_required_rows ?? 0} review required)
            </CardDescription>
          </div>
          <div className="flex flex-wrap gap-2">
            <Button size="xs" onClick={() => void handleRegenerate()} disabled={regenerating}>
              <RefreshCw className={`mr-1 h-3 w-3 ${regenerating ? "animate-spin" : ""}`} />
              {preview?.workbook_exists ? "Regenerate Excel After Review" : "Generate Excel & GIS"}
            </Button>
            {preview?.workbook_exists && (
              <a href={exportService.getDownloadUrl(surveyId, "xlsx")} download>
                <Button size="xs" variant="outline">
                  <FileSpreadsheet className="mr-1 h-3 w-3" /> Download Excel (.xlsx)
                </Button>
              </a>
            )}
            {artifacts.find((a) => a.name === "Asset Inventory CSV" && a.available) && (
              <a href={exportService.getDownloadUrl(surveyId, "csv")} download>
                <Button size="xs" variant="outline">
                  <Download className="mr-1 h-3 w-3" /> CSV
                </Button>
              </a>
            )}
          </div>
        </CardHeader>
        <CardContent>
          {preview && preview.rows.length > 0 ? (
            <div className="max-h-72 overflow-auto rounded-md border">
              <table className="w-full text-left text-[11px]">
                <thead className="sticky top-0 border-b bg-muted text-[10px] text-muted-foreground uppercase">
                  <tr>
                    <th className="p-2">Asset ID</th>
                    <th className="p-2">Class</th>
                    <th className="p-2">Det/Cls Conf</th>
                    <th className="p-2">Latitude</th>
                    <th className="p-2">Longitude</th>
                    <th className="p-2">Coord Status</th>
                    <th className="p-2">Source Video</th>
                    <th className="p-2">Frame</th>
                    <th className="p-2">Review</th>
                  </tr>
                </thead>
                <tbody className="divide-y font-mono">
                  {preview.rows.slice(0, 50).map((r) => (
                    <tr key={String(r.asset_id)} className="hover:bg-muted/30">
                      <td className="p-2 font-semibold">{String(r.asset_id)}</td>
                      <td className="p-2">{String(r.predicted_asset_class || "—")}</td>
                      <td className="p-2">
                        {r.detection_confidence !== null ? Number(r.detection_confidence).toFixed(2) : "—"} /{" "}
                        {r.classification_confidence !== null ? Number(r.classification_confidence).toFixed(2) : "—"}
                      </td>
                      <td className="p-2">{r.latitude !== null ? Number(r.latitude).toFixed(6) : ""}</td>
                      <td className="p-2">{r.longitude !== null ? Number(r.longitude).toFixed(6) : ""}</td>
                      <td className="p-2">{String(r.coordinate_status)}</td>
                      <td className="p-2">{String(r.source_video || "—")}</td>
                      <td className="p-2">{String(r.global_frame_index ?? "—")}</td>
                      <td className="p-2">{r.review_required ? "Yes" : "No"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <p className="py-4 text-xs text-muted-foreground">
              No physical asset rows persisted yet. Complete automation populates the 5-sheet workbook preview here.
            </p>
          )}
        </CardContent>
      </Card>

      {/* Offline GIS Visualization */}
      <CoordinatePlot
        points={gisPoints}
        title="GIS Asset Map Preview (KML / GeoJSON uses longitude, latitude order; assets without valid coordinates excluded)"
        onSelect={(pt) => router.push(`/assets/${pt.id}`)}
        height={260}
      />

      {/* All Survey Artifacts & Downloads */}
      <Card>
        <CardHeader>
          <CardTitle className="text-base">All Survey Artifacts & Downloads</CardTitle>
          <CardDescription className="text-xs">
            Only existing, validated files on disk are enabled for secure download.
          </CardDescription>
        </CardHeader>
        <CardContent>
          <div className="overflow-x-auto rounded-md border">
            <table className="w-full text-left text-xs">
              <thead className="border-b bg-muted/50 text-[11px] text-muted-foreground uppercase">
                <tr>
                  <th className="p-2 font-semibold">Artifact</th>
                  <th className="p-2 font-semibold">Category</th>
                  <th className="p-2 font-semibold">Session</th>
                  <th className="p-2 font-semibold">Size</th>
                  <th className="p-2 font-semibold">Status</th>
                  <th className="p-2 text-right font-semibold">Download</th>
                </tr>
              </thead>
              <tbody className="divide-y">
                {artifacts.map((art, i) => (
                  <tr key={`${art.name}-${art.session_id || i}`} className="hover:bg-muted/30">
                    <td className="p-2 font-medium">{art.name}</td>
                    <td className="p-2 uppercase text-[10px] text-muted-foreground">{art.category}</td>
                    <td className="p-2 font-mono text-[11px]">{art.session_id || "survey"}</td>
                    <td className="p-2 font-mono text-[11px] tabular-nums">
                      {art.available ? `${(art.file_size_bytes / 1024).toFixed(1)} KB` : "—"}
                    </td>
                    <td className="p-2">
                      <StatusBadge status={art.available ? "available" : "unavailable"} />
                    </td>
                    <td className="p-2 text-right">
                      {art.available && art.download_url ? (
                        <a href={resolveApiUrl(art.download_url)} download>
                          <Button size="xs" variant="outline">
                            <Download className="mr-1 h-3 w-3" /> Download
                          </Button>
                        </a>
                      ) : (
                        <span className="text-[11px] text-muted-foreground">Not generated</span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </CardContent>
      </Card>
    </div>
  );
}
