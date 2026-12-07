"use client";

import React, { useCallback, useEffect, useMemo, useState } from "react";
import Link from "next/link";
import { RadioTower, Search } from "lucide-react";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { StatusBadge } from "@/components/shared/StatusBadge";
import { EmptyState } from "@/components/shared/EmptyState";
import { assetService } from "@/services/asset-service";
import type { PhysicalAssetSummary } from "@/types";

export function AssetInventoryPanel({ surveyId }: { surveyId: string }) {
  const [assets, setAssets] = useState<PhysicalAssetSummary[]>([]);
  const [trackStats, setTrackStats] = useState<{ total_tracks: number; total_detections: number }>({
    total_tracks: 0,
    total_detections: 0,
  });
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [search, setSearch] = useState("");
  const [classFilter, setClassFilter] = useState("all");
  const [materialFilter, setMaterialFilter] = useState("all");
  const [reviewFilter, setReviewFilter] = useState("all");
  const [coordFilter, setCoordFilter] = useState("all");
  const [minConf, setMinConf] = useState(0);
  const [failedCrops, setFailedCrops] = useState<Record<string, boolean>>({});
  const [page, setPage] = useState(1);
  const pageSize = 20;

  const load = useCallback(async () => {
    try {
      const [list, tr, det] = await Promise.all([
        assetService.listSurveyAssets(surveyId),
        assetService.listTracks(surveyId).catch(() => ({ total_tracks: 0, tracks: [] })),
        assetService.listDetections(surveyId, 1, 1).catch(() => ({ total: 0, items: [] })),
      ]);
      setAssets(list);
      setTrackStats({ total_tracks: tr.total_tracks, total_detections: det.total });
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load assets.");
    } finally {
      setLoading(false);
    }
  }, [surveyId]);

  useEffect(() => {
    void Promise.resolve().then(() => load());
  }, [load]);

  const materialOptions = useMemo(() => {
    const vals = new Set<string>();
    for (const a of assets) {
      if (a.pole_material) vals.add(a.pole_material);
    }
    return Array.from(vals).sort();
  }, [assets]);

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    return assets.filter((a) => {
      if (q && !a.asset_code.toLowerCase().includes(q)) return false;
      if (classFilter !== "all" && a.predicted_class !== classFilter) return false;
      if (materialFilter === "unavailable" && a.pole_material !== null) return false;
      if (materialFilter !== "all" && materialFilter !== "unavailable" && a.pole_material !== materialFilter)
        return false;
      if (reviewFilter === "review" && !a.review_required) return false;
      if (reviewFilter === "clear" && a.review_required) return false;
      if (coordFilter !== "all" && a.coordinate_status !== coordFilter) return false;
      if (minConf > 0 && (a.classification_confidence ?? 0) < minConf) return false;
      return true;
    });
  }, [assets, search, classFilter, materialFilter, reviewFilter, coordFilter, minConf]);

  const totalPages = Math.max(1, Math.ceil(filtered.length / pageSize));
  const paged = filtered.slice((page - 1) * pageSize, page * pageSize);

  return (
    <div className="space-y-4">
      {error && (
        <div className="rounded-md border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700">
          {error}
        </div>
      )}

      {/* Tracking & Deduplication Summary */}
      <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4">
        <div className="rounded-lg border bg-card p-3">
          <div className="text-[10px] text-muted-foreground uppercase">Raw Detections</div>
          <div className="text-xl font-bold tabular-nums">{trackStats.total_detections}</div>
        </div>
        <div className="rounded-lg border bg-card p-3">
          <div className="text-[10px] text-muted-foreground uppercase">Tracks</div>
          <div className="text-xl font-bold tabular-nums">{trackStats.total_tracks}</div>
        </div>
        <div className="rounded-lg border bg-card p-3">
          <div className="text-[10px] text-muted-foreground uppercase">Unique Physical Poles</div>
          <div className="text-xl font-bold text-emerald-700 tabular-nums">{assets.length}</div>
        </div>
        <div className="rounded-lg border bg-card p-3">
          <div className="text-[10px] text-muted-foreground uppercase">Requires Review</div>
          <div className="text-xl font-bold text-amber-700 tabular-nums">
            {assets.filter((a) => a.review_required).length}
          </div>
        </div>
      </div>

      <Card>
        <CardHeader>
          <CardTitle className="text-base">
            Identified Physical Electrical Assets ({filtered.length})
          </CardTitle>
          <CardDescription className="text-xs">
            One deduplicated row per unique physical pole with independent top-view geolocation and classification-view inference.
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-3">
          {/* Filters */}
          <div className="flex flex-wrap items-center gap-2">
            <div className="relative w-52">
              <Search className="absolute top-2 left-2.5 h-3.5 w-3.5 text-muted-foreground" />
              <input
                type="text"
                value={search}
                onChange={(e) => {
                  setSearch(e.target.value);
                  setPage(1);
                }}
                placeholder="Search Asset ID..."
                className="w-full rounded-md border bg-background py-1.5 pr-3 pl-8 text-xs"
              />
            </div>

            <select
              value={classFilter}
              onChange={(e) => {
                setClassFilter(e.target.value);
                setPage(1);
              }}
              className="rounded-md border bg-background px-2.5 py-1.5 text-xs"
            >
              <option value="all">All Classes</option>
              <option value="11kv_pole">11kv_pole</option>
              <option value="33kv_pole">33kv_pole</option>
              <option value="dtc">dtc</option>
              <option value="lt_pole">lt_pole</option>
              <option value="ht_lt_composite">ht_lt_composite (manual)</option>
            </select>

            <select
              value={coordFilter}
              onChange={(e) => {
                setCoordFilter(e.target.value);
                setPage(1);
              }}
              className="rounded-md border bg-background px-2.5 py-1.5 text-xs"
            >
              <option value="all">All Coord Statuses</option>
              <option value="estimated">Estimated</option>
              <option value="requires_review">Requires Review</option>
              <option value="verified">Verified</option>
              <option value="unavailable">Unavailable</option>
            </select>

            <select
              value={materialFilter}
              onChange={(e) => {
                setMaterialFilter(e.target.value);
                setPage(1);
              }}
              className="rounded-md border bg-background px-2.5 py-1.5 text-xs"
            >
              <option value="all">All Materials</option>
              <option value="unavailable">Material Unavailable</option>
              {materialOptions.map((m) => (
                <option key={m} value={m}>
                  {m}
                </option>
              ))}
            </select>

            <select
              value={reviewFilter}
              onChange={(e) => {
                setReviewFilter(e.target.value);
                setPage(1);
              }}
              className="rounded-md border bg-background px-2.5 py-1.5 text-xs"
            >
              <option value="all">All Review States</option>
              <option value="review">Review Required</option>
              <option value="clear">No Review Flag</option>
            </select>

            <label className="inline-flex items-center gap-1.5 text-xs text-muted-foreground">
              Min Cls Conf:
              <input
                type="number"
                min={0}
                max={1}
                step="0.05"
                value={minConf}
                onChange={(e) => setMinConf(Number(e.target.value) || 0)}
                className="w-16 rounded border bg-background px-2 py-1 text-xs text-foreground"
              />
            </label>
          </div>

          {loading ? (
            <p className="py-8 text-center text-xs text-muted-foreground">Loading assets...</p>
          ) : paged.length === 0 ? (
            <EmptyState
              icon={RadioTower}
              title="No physical assets generated yet"
              description="Physical pole assets appear here after Complete Automation finishes pole detection, tracking, geolocation, and classification."
            />
          ) : (
            <>
              <div className="overflow-x-auto rounded-md border">
                <table className="w-full text-left text-xs">
                  <thead className="border-b bg-muted/50 text-[11px] text-muted-foreground uppercase">
                    <tr>
                      <th className="p-2 font-semibold">Asset ID</th>
                      <th className="p-2 font-semibold">Crop</th>
                      <th className="p-2 font-semibold">Predicted Class</th>
                      <th className="p-2 font-semibold">Det / Cls Conf</th>
                      <th className="p-2 font-semibold">Latitude / Longitude</th>
                      <th className="p-2 font-semibold">Coord Quality</th>
                      <th className="p-2 font-semibold">Coord Status</th>
                      <th className="p-2 font-semibold">Material / Conf</th>
                      <th className="p-2 font-semibold">Source References</th>
                      <th className="p-2 font-semibold">Review</th>
                      <th className="p-2 text-right font-semibold">Details</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y">
                    {paged.map((a) => (
                      <tr key={a.id} className="hover:bg-muted/30">
                        <td className="p-2 font-mono font-semibold">{a.asset_code}</td>
                        <td className="p-2">
                          {failedCrops[a.id] ? (
                            <div className="flex h-10 w-10 items-center justify-center rounded border bg-muted text-[9px] text-muted-foreground">
                              N/A
                            </div>
                          ) : (
                            <img
                              src={assetService.getAssetImageUrl(a.id, "classification_view")}
                              alt={a.asset_code}
                              loading="lazy"
                              onError={() =>
                                setFailedCrops((prev) => ({ ...prev, [a.id]: true }))
                              }
                              className="h-10 w-10 rounded border object-cover bg-muted"
                            />
                          )}
                        </td>
                        <td className="p-2 font-mono font-medium">
                          {a.predicted_class || "—"}
                        </td>
                        <td className="p-2 font-mono text-[11px] tabular-nums">
                          {a.detection_confidence?.toFixed(2) ?? "—"} /{" "}
                          {a.classification_confidence?.toFixed(2) ?? "—"}
                        </td>
                        <td className="p-2 font-mono text-[11px] tabular-nums">
                          {a.latitude !== null && a.longitude !== null
                            ? `${a.latitude.toFixed(8)}, ${a.longitude.toFixed(8)}`
                            : "Unavailable"}
                        </td>
                        <td className="p-2 font-mono text-[11px] tabular-nums">
                          {a.coordinate_quality_score !== null
                            ? a.coordinate_quality_score.toFixed(3)
                            : "—"}
                        </td>
                        <td className="p-2">
                          <StatusBadge status={a.coordinate_status} />
                        </td>
                        <td className="p-2 text-[11px]">
                          {a.pole_material
                            ? `${a.pole_material}${typeof a.material_confidence === "number" ? ` (${(a.material_confidence * 100).toFixed(1)}%)` : ""}`
                            : "Unavailable"}
                        </td>
                        <td className="p-2 font-mono text-[10px] text-muted-foreground">
                          {a.source_type === "geotagged_images" ? (
                            <>
                              <div className="max-w-[180px] truncate font-medium text-foreground" title={a.source_image_path || ""}>
                                {a.source_image_filename || a.source_video || "—"}
                              </div>
                              <div>{a.capture_timestamp || a.recording_timestamp || "—"}</div>
                              <div>{a.coordinate_source || "image_metadata"}</div>
                            </>
                          ) : (
                            <>
                              <div className="max-w-[180px] truncate" title={a.source_video || ""}>
                                {a.source_video ? a.source_video.split(/[\\/]/).pop() : "—"}
                              </div>
                              <div>
                                Src #{a.source_frame_index ?? "—"} · Global #{a.global_frame_index ?? "—"}
                              </div>
                              <div>{a.recording_timestamp || "—"}</div>
                            </>
                          )}
                        </td>
                        <td className="p-2">
                          <StatusBadge status={a.review_required ? "requires_review" : "confident"} />
                        </td>
                        <td className="p-2 text-right">
                          <Link href={`/assets/${a.id}`}>
                            <Button size="xs" variant="outline">
                              Inspect
                            </Button>
                          </Link>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              {totalPages > 1 && (
                <div className="flex items-center justify-between text-xs text-muted-foreground">
                  <span>
                    Page {page} of {totalPages}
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
            </>
          )}
        </CardContent>
      </Card>
    </div>
  );
}
