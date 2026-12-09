"use client";

import React, { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import { MapPin } from "lucide-react";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { StatusBadge } from "@/components/shared/StatusBadge";
import { EmptyState } from "@/components/shared/EmptyState";
import { CoordinatePlot, type CoordinatePoint } from "@/components/shared/CoordinatePlot";
import { assetService } from "@/services/asset-service";
import type { GeolocationContextResponse, PhysicalAssetSummary } from "@/types";

export function GeolocationReviewPanel({ surveyId }: { surveyId: string }) {
  const [assets, setAssets] = useState<PhysicalAssetSummary[]>([]);
  const [selectedId, setSelectedId] = useState("");
  const [windowSize, setWindowSize] = useState<6 | 15 | 30 | 60>(6);
  const [geoCtx, setGeoCtx] = useState<GeolocationContextResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [reviewer, setReviewer] = useState("engineer");
  const [latInput, setLatInput] = useState("");
  const [lonInput, setLonInput] = useState("");
  const [notes, setNotes] = useState("");
  const [msg, setMsg] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [failedTopViewIds, setFailedTopViewIds] = useState<Record<string, boolean>>({});

  const loadAssets = useCallback(async () => {
    try {
      const list = await assetService.listSurveyAssets(surveyId);
      setAssets(list);
      if (list.length > 0 && !selectedId) {
        const firstReview = list.find((a) => a.review_required) || list[0];
        setSelectedId(firstReview.id);
      }
    } finally {
      setLoading(false);
    }
  }, [surveyId, selectedId]);

  useEffect(() => {
    void Promise.resolve().then(() => loadAssets());
  }, [loadAssets]);

  const selectedAsset = assets.find((a) => a.id === selectedId);

  const loadGeoContext = useCallback(async () => {
    if (!selectedId) return;
    try {
      const res = await assetService.getGeolocationContext(selectedId, windowSize);
      setGeoCtx(res);
      setLatInput(res.selected_latitude !== null ? String(res.selected_latitude) : "");
      setLonInput(res.selected_longitude !== null ? String(res.selected_longitude) : "");
    } catch {
      setGeoCtx(null);
    }
  }, [selectedId, windowSize]);

  useEffect(() => {
    void Promise.resolve().then(() => loadGeoContext());
  }, [loadGeoContext]);

  const handleDecision = async (
    decision: "approved" | "corrected" | "flagged_duplicate" | "unresolved"
  ) => {
    if (!selectedId) return;
    setErr(null);
    setMsg(null);
    try {
      const payload: Parameters<typeof assetService.submitReview>[1] = {
        reviewer: reviewer.trim() || "engineer",
        decision,
        notes: notes.trim() || undefined,
      };
      if (decision === "corrected") {
        const lat = Number(latInput);
        const lon = Number(lonInput);
        if (!Number.isFinite(lat) || !Number.isFinite(lon)) {
          setErr("Enter valid numeric latitude and longitude to save a correction.");
          return;
        }
        payload.reviewed_latitude = lat;
        payload.reviewed_longitude = lon;
      }
      await assetService.submitReview(selectedId, payload);
      setMsg(`Review recorded (${decision}) for ${selectedAsset?.asset_code}.`);
      await loadAssets();
      await loadGeoContext();
    } catch (e) {
      setErr(e instanceof Error ? e.message : "Failed to submit geolocation review.");
    }
  };

  if (loading) {
    return <p className="py-8 text-center text-xs text-muted-foreground">Loading geolocation data...</p>;
  }

  if (assets.length === 0) {
    return (
      <EmptyState
        icon={MapPin}
        title="No assets available for geolocation review"
        description="Run Complete Automation to detect poles, select top-view observations, and analyze neighbouring GPS consistency."
      />
    );
  }

  const plotPoints: CoordinatePoint[] = (geoCtx?.entries || [])
    .filter((e) => e.latitude !== null && e.longitude !== null)
    .map((e) => ({
      id: `t-${e.telemetry_index}`,
      label: e.is_selected_center ? "Center" : `${e.relative_entry >= 0 ? "+" : ""}${e.relative_entry}`,
      latitude: Number(e.latitude),
      longitude: Number(e.longitude),
      category: e.is_selected_center ? "selected" : "gps_sample",
      inCluster: e.in_cluster,
    }));

  if (geoCtx?.selected_latitude !== null && geoCtx?.selected_longitude !== null && geoCtx) {
    plotPoints.push({
      id: "selected-rep",
      label: `${geoCtx.asset_code} Rep`,
      latitude: geoCtx.selected_latitude,
      longitude: geoCtx.selected_longitude,
      category: "selected",
      status: geoCtx.coordinate_status,
    });
  }

  return (
    <div className="space-y-4">
      <div className="rounded-md border border-sky-200 bg-sky-50 px-3 py-2 text-xs text-sky-900 dark:border-sky-900 dark:bg-sky-950/30 dark:text-sky-200">
        <strong>Geolocation Scope Notice:</strong> Original SRT coordinates represent drone positions, not automatically exact pole bases. Repeated GPS values are not proof of overhead alignment. Status becomes{" "}
        <code className="font-mono">verified</code> only after authorized review.
      </div>

      <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border bg-card p-3">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-xs font-semibold">Inspect Asset:</span>
          <select
            value={selectedId}
            onChange={(e) => setSelectedId(e.target.value)}
            className="rounded-md border bg-background px-2.5 py-1 text-xs"
          >
            {assets.map((a) => (
              <option key={a.id} value={a.id}>
                {a.asset_code} — {a.coordinate_status} ({a.predicted_class || "unclassified"})
              </option>
            ))}
          </select>
          {selectedAsset && <StatusBadge status={selectedAsset.coordinate_status} />}
        </div>

        <div className="flex items-center gap-1.5">
          <span className="text-xs text-muted-foreground">Diagnostic Window (±N):</span>
          {([6, 15, 30, 60] as const).map((w) => (
            <Button
              key={w}
              size="xs"
              variant={windowSize === w ? "default" : "outline"}
              onClick={() => setWindowSize(w)}
            >
              ±{w}
            </Button>
          ))}
        </div>
      </div>

      {selectedAsset && (
        <div className="grid gap-4 lg:grid-cols-3">
          <Card>
            <CardHeader>
              <CardTitle className="text-sm">
                {selectedAsset.source_type === "geotagged_images"
                  ? "Selected Image Geolocation Evidence"
                  : "Selected Top-View Evidence"}
              </CardTitle>
              <CardDescription className="text-[11px]">
                {selectedAsset.source_type === "geotagged_images"
                  ? `Image: ${selectedAsset.source_image_filename || selectedAsset.source_video || "—"} · Method: ${selectedAsset.coordinate_method || "—"}`
                  : `Global Frame #${selectedAsset.global_frame_index ?? "—"} · Method: ${selectedAsset.coordinate_method || "—"}`}
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-3 text-xs">
              {failedTopViewIds[selectedAsset.id] ? (
                <div className="flex aspect-square w-full items-center justify-center rounded-md border bg-muted/40 p-4 text-center text-xs text-muted-foreground">
                  No valid preview crop available for {selectedAsset.asset_code}. Inspect full asset dossier for views.
                </div>
              ) : (
                <img
                  src={assetService.getAssetImageUrl(
                    selectedAsset.id,
                    selectedAsset.source_type === "geotagged_images" && !selectedAsset.top_view_image_path
                      ? "classification_view"
                      : "top_view"
                  )}
                  alt={`${selectedAsset.asset_code} view`}
                  onError={() =>
                    setFailedTopViewIds((prev) => ({ ...prev, [selectedAsset.id]: true }))
                  }
                  className="aspect-square w-full rounded-md border bg-muted object-contain"
                />
              )}
              <div className="space-y-1">
                <div className="flex justify-between">
                  <span className="text-muted-foreground">Representative GPS:</span>
                  <span className="font-mono">
                    {selectedAsset.latitude !== null && selectedAsset.longitude !== null
                      ? `${selectedAsset.latitude.toFixed(8)}, ${selectedAsset.longitude.toFixed(8)}`
                      : "Unavailable"}
                  </span>
                </div>
                <div className="flex items-center justify-between">
                  <span className="text-muted-foreground">Coordinate Status:</span>
                  <StatusBadge status={selectedAsset.coordinate_status} />
                </div>
                <div className="flex justify-between">
                  <span className="text-muted-foreground">Quality / Dispersion:</span>
                  <span className="font-mono">
                    {selectedAsset.coordinate_quality_score?.toFixed(3) ?? "—"} /{" "}
                    {selectedAsset.gps_dispersion_meters?.toFixed(2) ?? "—"}m
                  </span>
                </div>
                {selectedAsset.review_reason && (
                  <div className="rounded border border-amber-200 bg-amber-50 p-2 text-[11px] text-amber-900">
                    {selectedAsset.review_reason}
                  </div>
                )}
              </div>

              <div className="space-y-2 border-t pt-3">
                <div className="font-semibold">Manual Coordinate Verification</div>
                {err && <div className="text-red-600">{err}</div>}
                {msg && <div className="text-emerald-700">{msg}</div>}
                <input
                  type="text"
                  value={reviewer}
                  onChange={(e) => setReviewer(e.target.value)}
                  placeholder="Reviewer name"
                  className="w-full rounded border bg-background px-2 py-1 text-xs"
                />
                <div className="grid grid-cols-2 gap-1.5">
                  <input
                    type="text"
                    value={latInput}
                    onChange={(e) => setLatInput(e.target.value)}
                    placeholder="Latitude"
                    className="rounded border bg-background px-2 py-1 font-mono text-xs"
                  />
                  <input
                    type="text"
                    value={lonInput}
                    onChange={(e) => setLonInput(e.target.value)}
                    placeholder="Longitude"
                    className="rounded border bg-background px-2 py-1 font-mono text-xs"
                  />
                </div>
                <input
                  type="text"
                  value={notes}
                  onChange={(e) => setNotes(e.target.value)}
                  placeholder="Verification notes..."
                  className="w-full rounded border bg-background px-2 py-1 text-xs"
                />
                <div className="flex flex-wrap gap-1.5">
                  <Button size="xs" onClick={() => void handleDecision("approved")}>
                    Confirm Coordinate
                  </Button>
                  <Button size="xs" variant="outline" onClick={() => void handleDecision("corrected")}>
                    Save Corrected GPS
                  </Button>
                  <Button size="xs" variant="ghost" onClick={() => void handleDecision("unresolved")}>
                    Mark Unresolved
                  </Button>
                </div>
                <Link href={`/assets/${selectedAsset.id}`} className="block text-[11px] text-primary hover:underline">
                  Open full asset dossier →
                </Link>
              </div>
            </CardContent>
          </Card>

          <div className="space-y-4 lg:col-span-2">
            <CoordinatePlot
              points={plotPoints}
              title={`Neighbouring GPS Cluster (±${windowSize} SRT entries)`}
              height={240}
            />

            <Card>
              <CardHeader>
                <CardTitle className="text-sm">
                  {selectedAsset.source_type === "geotagged_images"
                    ? "Image EXIF / XMP Metadata Candidates"
                    : `Neighbouring SRT Telemetry Entries (±${windowSize})`}
                </CardTitle>
              </CardHeader>
              <CardContent>
                {selectedAsset.source_type === "geotagged_images" && geoCtx?.coordinate_provenance ? (
                  <pre className="max-h-72 overflow-auto rounded-md border bg-muted/20 p-3 font-mono text-[11px]">
                    {JSON.stringify(geoCtx.coordinate_provenance, null, 2)}
                  </pre>
                ) : (
                <div className="max-h-72 overflow-auto rounded-md border">
                  <table className="w-full text-left text-xs">
                    <thead className="sticky top-0 border-b bg-muted text-[10px] text-muted-foreground uppercase">
                      <tr>
                        <th className="p-2">Rel</th>
                        <th className="p-2">Frame</th>
                        <th className="p-2">Latitude</th>
                        <th className="p-2">Longitude</th>
                        <th className="p-2">Distance (m)</th>
                        <th className="p-2">Cluster</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y font-mono text-[11px]">
                      {(geoCtx?.entries || []).map((e) => (
                        <tr
                          key={e.telemetry_index}
                          className={
                            e.is_selected_center
                              ? "bg-amber-50 font-semibold dark:bg-amber-950/30"
                              : "hover:bg-muted/30"
                          }
                        >
                          <td className="p-2">
                            {e.relative_entry >= 0 ? `+${e.relative_entry}` : e.relative_entry}
                          </td>
                          <td className="p-2">{e.frame_index ?? "—"}</td>
                          <td className="p-2">{e.latitude?.toFixed(8) ?? "—"}</td>
                          <td className="p-2">{e.longitude?.toFixed(8) ?? "—"}</td>
                          <td className="p-2">{e.distance_from_selected_m?.toFixed(2) ?? "—"}</td>
                          <td className="p-2">
                            {e.is_selected_center
                              ? "Selected Frame"
                              : e.in_cluster
                                ? "In Cluster"
                                : "Outside"}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                )}
              </CardContent>
            </Card>
          </div>
        </div>
      )}
    </div>
  );
}
