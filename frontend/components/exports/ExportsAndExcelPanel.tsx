"use client";

import React, { useCallback, useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import {
  Archive,
  CheckCircle2,
  Download,
  FileSpreadsheet,
  FolderArchive,
  RefreshCw,
  ShieldAlert,
} from "lucide-react";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { StatusBadge } from "@/components/shared/StatusBadge";
import { CoordinatePlot, type CoordinatePoint } from "@/components/shared/CoordinatePlot";
import { AnnotatedInferenceVideoCard } from "@/components/video/AnnotatedInferenceVideoCard";
import { resolveApiUrl } from "@/services/api";
import { exportService } from "@/services/export-service";
import { assetService } from "@/services/asset-service";
import type { FinalExportsSummary, PhysicalAssetSummary } from "@/types";

export function ExportsAndExcelPanel({ surveyId }: { surveyId: string }) {
  const router = useRouter();
  const [finalExports, setFinalExports] = useState<FinalExportsSummary | null>(null);
  const [exportPolicy, setExportPolicy] = useState<"draft_include_proposed" | "approved_only">(
    "draft_include_proposed"
  );
  const [activeCatTab, setActiveCatTab] = useState<"HT" | "LT" | "DTC" | "HTLT">("HT");
  const [catPreview, setCatPreview] = useState<{
    category: string;
    filename: string;
    column_count: number;
    headers: string[];
    total_rows: number;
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

  const loadCategoryPreview = useCallback(
    async (cat: "HT" | "LT" | "DTC" | "HTLT") => {
      try {
        const res = await exportService.previewFinalCategoryExcel(surveyId, cat, 30);
        setCatPreview(res);
      } catch {
        setCatPreview(null);
      }
    },
    [surveyId]
  );

  const load = useCallback(async () => {
    try {
      const [fe, arts, aList] = await Promise.all([
        exportService.getFinalExports(surveyId).catch(() => null),
        exportService.listAllArtifacts(surveyId),
        assetService.listSurveyAssets(surveyId),
      ]);
      setFinalExports(fe);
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

  useEffect(() => {
    if (finalExports?.generated) {
      void Promise.resolve().then(() => loadCategoryPreview(activeCatTab));
    }
  }, [finalExports?.generated, activeCatTab, loadCategoryPreview]);

  const handleRegenerate = async () => {
    setRegenerating(true);
    setError(null);
    setMsg(null);
    try {
      await exportService.regenerateExports(surveyId, exportPolicy);
      setMsg(
        `Category Excel workbooks, full-pole image folders, and deliverable ZIPs regenerated (${exportPolicy === "approved_only" ? "Approved Only" : "Draft — Proposed + Verified"}).`
      );
      await load();
      await loadCategoryPreview(activeCatTab);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to regenerate exports.");
    } finally {
      setRegenerating(false);
    }
  };

  const vr = finalExports?.validation_report;
  const itemsByKey = Object.fromEntries((finalExports?.items || []).map((it) => [it.key, it]));

  const excelItems = (finalExports?.items || []).filter((i) => i.group === "excel");
  const imageItems = (finalExports?.items || []).filter((i) => i.group === "images");
  const packageItems = (finalExports?.items || []).filter((i) => i.group === "package");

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

  const previewKeys = [
    "substation_code",
    "feeder_code",
    "landmark",
    "pole_category",
    "voltage_level",
    "pole_type",
    "pole_height",
    "clearance_from_ground",
    "location_code_x",
    "location_code_y",
    "latitude",
    "longitude",
    "drone_image_reference",
    "pole_number_id",
  ];

  const expectedColsForCategory = (cat: string): number => {
    if (cat === "LT") return vr?.schema_column_counts_by_category?.LT ?? 107;
    return vr?.schema_column_counts_by_category?.[cat] ?? 81;
  };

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

      {/* Primary Phase 8/9 Unified Deliverables & Bundles */}
      <Card>
        <CardHeader className="flex flex-row flex-wrap items-center justify-between gap-3">
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <CardTitle className="text-base">
                Final MSEDCL Deliverables (4 Category Workbooks, Image Folders &amp; ZIPs)
              </CardTitle>
              <StatusBadge
                status={
                  vr?.export_status === "validated_clean"
                    ? "completed"
                    : vr?.validation_passed
                      ? "requires_review"
                      : finalExports?.generated
                        ? "failed"
                        : "unavailable"
                }
              />
            </div>
            <CardDescription className="text-xs">
              {vr
                ? `Export v${vr.export_version ?? 1} · Schema v${vr.schema_version ?? "4.0"} (HT/DTC/Composite: ${expectedColsForCategory("HT")} cols · LT: ${expectedColsForCategory("LT")} cols) · ${vr.export_policy === "approved_only" ? "Approved Final Policy" : "Draft — Includes Unreviewed Proposed"} · Included: ${vr.included_assets_count ?? 0}/${vr.total_physical_asset_candidates ?? 0} assets · Pending review: ${vr.assets_pending_review_total ?? 0}`
                : "Generate final category-wise Excel workbooks (HT/DTC/Composite: 81 cols; LT: 107 cols), class-wise full-pole image ZIPs, and complete deliverable bundles."}
            </CardDescription>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <select
              value={exportPolicy}
              onChange={(e) =>
                setExportPolicy(e.target.value as "draft_include_proposed" | "approved_only")
              }
              className="rounded border bg-background px-2.5 py-1 text-xs"
            >
              <option value="draft_include_proposed">Draft (Proposed + Reviewed)</option>
              <option value="approved_only">Final (Approved Assets Only)</option>
            </select>
            <Button size="xs" onClick={() => void handleRegenerate()} disabled={regenerating}>
              <RefreshCw className={`mr-1 h-3 w-3 ${regenerating ? "animate-spin" : ""}`} />
              {finalExports?.generated ? "Regenerate Final Exports" : "Generate Final Exports"}
            </Button>
          </div>
        </CardHeader>

        <CardContent className="space-y-4">
          {vr && (
            <div
              className={`flex flex-wrap items-start gap-2 rounded-md border px-3 py-2 text-xs ${
                vr.validation_passed && (vr.included_assets_still_requiring_review ?? 0) === 0
                  ? "border-emerald-200 bg-emerald-50 text-emerald-900"
                  : "border-amber-200 bg-amber-50 text-amber-900"
              }`}
            >
              {vr.validation_passed && (vr.included_assets_still_requiring_review ?? 0) === 0 ? (
                <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-600" />
              ) : (
                <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
              )}
              <div className="space-y-0.5">
                <div>
                  <strong>Validation:</strong>{" "}
                  {vr.validation_passed ? "Passed" : "Errors detected"} · Duplicate refs:{" "}
                  {vr.duplicate_asset_references ?? 0} · Missing image refs:{" "}
                  {vr.missing_image_refs_count ?? 0} · Excluded assets: {vr.excluded_assets_count ?? 0}
                </div>
                {vr.schema_version && (
                  <div className="text-[11px] opacity-90">
                    Sheet1 schema v{vr.schema_version}: HT ({expectedColsForCategory("HT")} cols), LT (
                    {expectedColsForCategory("LT")} cols), DTC ({expectedColsForCategory("DTC")} cols), Composite (
                    {expectedColsForCategory("HTLT")} cols)
                    {(vr.manual_rule_conflicts_count ?? 0) > 0
                      ? ` · Manual rule conflicts reported: ${vr.manual_rule_conflicts_count}`
                      : ""}
                  </div>
                )}
              </div>
            </div>
          )}

          {/* 4 Category Excel Workbooks */}
          <div className="space-y-1.5">
            <div className="text-xs font-semibold text-muted-foreground uppercase">
              Category-Wise Business Excel Workbooks (HT/DTC/Composite: 81 Cols · LT: 107 Cols)
            </div>
            <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-4">
              {excelItems.map((it) => (
                <div
                  key={it.key}
                  className="flex flex-col justify-between rounded-md border bg-card p-2.5 text-xs"
                >
                  <div>
                    <div className="font-semibold">{it.label}</div>
                    <div className="font-mono text-[11px] text-muted-foreground">
                      {it.item_count ?? 0} row(s) · {(it.file_size_bytes / 1024).toFixed(1)} KB
                    </div>
                  </div>
                  <div className="mt-2">
                    {it.available && it.download_url ? (
                      <a href={resolveApiUrl(it.download_url)} download>
                        <Button size="xs" variant="outline" className="w-full">
                          <FileSpreadsheet className="mr-1 h-3 w-3" /> Download Excel
                        </Button>
                      </a>
                    ) : (
                      <Button size="xs" variant="outline" className="w-full" disabled>
                        Not Generated
                      </Button>
                    )}
                  </div>
                </div>
              ))}
            </div>
          </div>

          {/* Complete Deliverable & Excel ZIP Bundles */}
          <div className="space-y-1.5">
            <div className="text-xs font-semibold text-muted-foreground uppercase">
              Downloadable Deliverable Packages
            </div>
            <div className="flex flex-wrap gap-2">
              {packageItems.map((it) =>
                it.available && it.download_url ? (
                  <a key={it.key} href={resolveApiUrl(it.download_url)} download>
                    <Button
                      size="xs"
                      variant={it.key === "complete_survey_deliverables" ? "default" : "outline"}
                    >
                      <Archive className="mr-1 h-3 w-3" />
                      {it.label} ({(it.file_size_bytes / 1024).toFixed(1)} KB)
                    </Button>
                  </a>
                ) : (
                  <Button key={it.key} size="xs" variant="outline" disabled>
                    <Archive className="mr-1 h-3 w-3" /> {it.label} (Unavailable)
                  </Button>
                )
              )}
              {itemsByKey.export_validation_report?.available &&
                itemsByKey.export_validation_report.download_url && (
                  <a
                    href={resolveApiUrl(itemsByKey.export_validation_report.download_url)}
                    download
                  >
                    <Button size="xs" variant="outline">
                      <Download className="mr-1 h-3 w-3" /> Export Validation Report (JSON)
                    </Button>
                  </a>
                )}
            </div>
          </div>

          {/* Class-wise & Combined Image Archives */}
          <div className="space-y-1.5">
            <div className="text-xs font-semibold text-muted-foreground uppercase">
              Class-Wise & Combined Full-Pole Image ZIP Downloads
            </div>
            <div className="flex flex-wrap gap-2">
              {imageItems.map((it) => {
                const hasImgs = (it.item_count ?? 0) > 0 && it.available && it.download_url;
                return hasImgs && it.download_url ? (
                  <a key={it.key} href={resolveApiUrl(it.download_url)} download>
                    <Button size="xs" variant="outline">
                      <FolderArchive className="mr-1 h-3 w-3" />
                      {it.label} ({it.item_count ?? 0})
                    </Button>
                  </a>
                ) : (
                  <Button
                    key={it.key}
                    size="xs"
                    variant="outline"
                    disabled
                    title="No exported images in this category yet."
                  >
                    <FolderArchive className="mr-1 h-3 w-3" />
                    {it.label} ({it.item_count ?? 0})
                  </Button>
                );
              })}
            </div>
          </div>

          {/* Category Workbook Live Row Preview */}
          {finalExports?.generated && (
            <div className="space-y-2 border-t pt-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="text-xs font-semibold">Unified Schema Workbook Preview</div>
                <div className="flex flex-wrap gap-1.5">
                  {(["HT", "LT", "DTC", "HTLT"] as const).map((cat) => (
                    <Button
                      key={cat}
                      size="xs"
                      variant={activeCatTab === cat ? "default" : "outline"}
                      onClick={() => setActiveCatTab(cat)}
                    >
                      {cat} ({vr?.excel_row_counts_by_category?.[cat] ?? 0})
                    </Button>
                  ))}
                </div>
              </div>
              {catPreview && catPreview.rows.length > 0 ? (
                <div className="max-h-64 overflow-auto rounded-md border">
                  <table className="w-full text-left text-[11px]">
                    <thead className="sticky top-0 border-b bg-muted text-[10px] text-muted-foreground">
                      <tr>
                        {previewKeys.map((k) => (
                          <th key={k} className="p-2 font-mono">
                            {k}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody className="divide-y font-mono">
                      {catPreview.rows.map((r, idx) => (
                        <tr key={idx} className="hover:bg-muted/30">
                          {previewKeys.map((k) => (
                            <td key={k} className="p-2">
                              {r[k] === null || r[k] === undefined || r[k] === "" ? (
                                <span className="text-muted-foreground/50">—</span>
                              ) : (
                                String(r[k])
                              )}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : (
                <p className="py-2 text-xs text-muted-foreground">
                  {activeCatTab} workbook contains 0 data rows (valid header-only {catPreview?.column_count ?? expectedColsForCategory(activeCatTab)}-column template generated).
                </p>
              )}
            </div>
          )}
        </CardContent>
      </Card>

      {/* Annotated Inference Video Playback & Download */}
      <AnnotatedInferenceVideoCard surveyId={surveyId} compact />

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
          <CardTitle className="text-base">All Survey Diagnostics & Preparation Artifacts</CardTitle>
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
