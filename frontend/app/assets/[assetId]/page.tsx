"use client";

import React, { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import { useParams } from "next/navigation";
import { ArrowLeft } from "lucide-react";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { StatusBadge } from "@/components/shared/StatusBadge";
import { assetService } from "@/services/asset-service";
import type { PhysicalAssetDetail } from "@/types";

export default function AssetDetailPage() {
  const params = useParams<{ assetId: string }>();
  const assetId = params.assetId;
  const [detail, setDetail] = useState<PhysicalAssetDetail | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [missingViews, setMissingViews] = useState<Record<string, boolean>>({});

  const load = useCallback(async () => {
    try {
      const res = await assetService.getAssetDetails(assetId);
      setDetail(res);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load asset details.");
    } finally {
      setLoading(false);
    }
  }, [assetId]);

  useEffect(() => {
    void Promise.resolve().then(() => load());
  }, [load]);

  if (loading) {
    return <p className="py-10 text-center text-xs text-muted-foreground">Loading asset dossier...</p>;
  }

  if (error || !detail) {
    return (
      <div className="rounded-md border border-red-200 bg-red-50 p-4 text-xs text-red-700">
        {error || "Asset not found."}
      </div>
    );
  }

  const topObs = detail.selected_observations.find((o) => o.view_type === "top_view");
  const clsObs = detail.selected_observations.find((o) => o.view_type === "classification_view");
  const geo = detail.geolocation_estimates[0];
  const cls = detail.classification_results[0];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <div className="flex items-center gap-2">
            <h1 className="font-mono text-xl font-bold">{detail.asset_code}</h1>
            <StatusBadge status={detail.coordinate_status} />
            <StatusBadge status={detail.review_required ? "requires_review" : "confident"} />
          </div>
          <p className="text-xs text-muted-foreground">
            {detail.survey_context
              ? `${detail.survey_context.substation_name} / ${detail.survey_context.feeder_name} (${detail.survey_context.network_type}) — ${detail.survey_context.survey_name}`
              : detail.survey_run_id}
          </p>
        </div>
        <Link href={`/surveys/${detail.survey_run_id}?tab=assets`}>
          <Button size="sm" variant="outline">
            <ArrowLeft className="mr-1.5 h-3.5 w-3.5" /> Back to Survey Inventory
          </Button>
        </Link>
      </div>

      {detail.review_reason && (
        <div className="rounded-md border border-amber-300 bg-amber-50 p-3 text-xs text-amber-900">
          <strong>Review Reason:</strong> {detail.review_reason}
        </div>
      )}

      {/* Independent Top-View & Classification-View Observation Cards */}
      <div className="grid gap-4 md:grid-cols-2">
        <Card>
          <CardHeader>
            <CardTitle className="text-base">
              {detail.source_type === "geotagged_images"
                ? "Image Metadata & Coordinates"
                : "Top-View Observation (Geolocation)"}
            </CardTitle>
            <CardDescription className="text-xs">
              {detail.source_type === "geotagged_images"
                ? `Source Image: ${detail.source_image_filename || detail.source_video || "—"} · Source: ${detail.coordinate_source || "—"}`
                : `Selected independently for coordinate estimation · Frame #${topObs?.frame_index ?? "—"} · Score: ${topObs?.suitability_score?.toFixed(3) ?? "—"}`}
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-2 text-xs">
            {detail.source_type === "geotagged_images" ? (
              <div className="space-y-1.5 rounded border bg-muted/20 p-3 font-mono text-[11px]">
                <div>Filename: {detail.source_image_filename || "—"}</div>
                <div>Capture Time: {detail.capture_timestamp || "Unavailable"}</div>
                <div>
                  Coordinates:{" "}
                  {detail.latitude !== null && detail.longitude !== null
                    ? `${detail.latitude.toFixed(8)}, ${detail.longitude.toFixed(8)}`
                    : "Unavailable"}
                </div>
                <div>Coordinate Source: {detail.coordinate_source || "—"}</div>
              </div>
            ) : !detail.top_view_image_path || missingViews.top_view ? (
              <div className="flex aspect-video w-full items-center justify-center rounded border bg-muted/40 p-4 text-center text-xs text-muted-foreground">
                No valid overhead top-view crop captured (oblique pole detections are excluded rather than substituted).
              </div>
            ) : (
              <img
                src={assetService.getAssetImageUrl(detail.id, "top_view")}
                alt={`${detail.asset_code} top view`}
                onError={() => setMissingViews((prev) => ({ ...prev, top_view: true }))}
                className="aspect-video w-full rounded border bg-muted object-contain"
              />
            )}
            <div className="font-mono text-[11px] text-muted-foreground">
              {detail.source_type === "geotagged_images"
                ? `Coordinate Status: ${detail.coordinate_status}`
                : `Method: ${topObs?.selection_method || "—"} | Source Frame: #${topObs?.source_frame_index ?? "—"} | Timestamp: ${topObs?.playback_timestamp || "—"}`}
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle className="text-base">Classification-View Observation</CardTitle>
            <CardDescription className="text-xs">
              {detail.source_type === "geotagged_images"
                ? `Orientation-corrected canonical pole image · Capture: ${detail.capture_timestamp || "—"}`
                : `Selected independently for electrical pole classification · Frame #${clsObs?.frame_index ?? "—"} · Score: ${clsObs?.suitability_score?.toFixed(3) ?? "—"}`}
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-2 text-xs">
            {!detail.classification_image_path || missingViews.classification_view ? (
              <div className="flex aspect-video w-full items-center justify-center rounded border bg-muted/40 p-4 text-center text-xs text-muted-foreground">
                Classification crop unavailable on disk.
              </div>
            ) : (
              <img
                src={assetService.getAssetImageUrl(detail.id, "classification_view")}
                alt={`${detail.asset_code} classification view`}
                onError={() =>
                  setMissingViews((prev) => ({ ...prev, classification_view: true }))
                }
                className="aspect-video w-full rounded border bg-muted object-contain"
              />
            )}
            <div className="font-mono text-[11px] text-muted-foreground">
              Method: {clsObs?.selection_method || (detail.source_type === "geotagged_images" ? "geotagged_image" : "—")} | Det Conf: {detail.detection_confidence?.toFixed(3) ?? "N/A (Bypassed)"}
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle className="text-base">Material Body Crop</CardTitle>
            <CardDescription className="text-xs">
              Unannotated body crop captured for pole material inspection
            </CardDescription>
          </CardHeader>
          <CardContent>
            {missingViews.material_view ? (
              <div className="flex aspect-video w-full items-center justify-center rounded border bg-muted/40 p-4 text-center text-xs text-muted-foreground">
                Material crop not saved for this asset.
              </div>
            ) : (
              <img
                src={assetService.getAssetImageUrl(detail.id, "material_view")}
                alt={`${detail.asset_code} material view`}
                onError={() =>
                  setMissingViews((prev) => ({ ...prev, material_view: true }))
                }
                className="aspect-video w-full rounded border bg-muted object-contain"
              />
            )}
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle className="text-base">Annotated Evidence Frame</CardTitle>
            <CardDescription className="text-xs">
              Source-resolution frame showing verified bounding box overlay
            </CardDescription>
          </CardHeader>
          <CardContent>
            {missingViews.annotated_frame ? (
              <div className="flex aspect-video w-full items-center justify-center rounded border bg-muted/40 p-4 text-center text-xs text-muted-foreground">
                Annotated evidence frame not available.
              </div>
            ) : (
              <img
                src={assetService.getAssetImageUrl(detail.id, "annotated_frame")}
                alt={`${detail.asset_code} annotated evidence frame`}
                onError={() =>
                  setMissingViews((prev) => ({ ...prev, annotated_frame: true }))
                }
                className="aspect-video w-full rounded border bg-muted object-contain"
              />
            )}
          </CardContent>
        </Card>
      </div>

      {/* Classification, Geolocation & Provenance */}
      <div className="grid gap-4 lg:grid-cols-3">
        <Card>
          <CardHeader>
            <CardTitle className="text-sm">Classification & Attributes</CardTitle>
          </CardHeader>
          <CardContent className="space-y-2 text-xs">
            <div className="flex justify-between">
              <span className="text-muted-foreground">Predicted Class:</span>
              <span className="font-mono font-bold">{detail.predicted_class || "—"}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-muted-foreground">Confidence:</span>
              <span className="font-mono">{detail.classification_confidence?.toFixed(4) ?? "—"}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-muted-foreground">Model Version:</span>
              <span className="font-mono">{detail.classification_model_version || "—"}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-muted-foreground">Pole Material:</span>
              <span className="font-mono">
                {detail.pole_material || "Unavailable"}
                {typeof detail.material_confidence === "number"
                  ? ` (${(detail.material_confidence * 100).toFixed(2)}%)`
                  : ""}
              </span>
            </div>
            {cls && (
              <div className="space-y-1 border-t pt-2">
                {Object.entries(cls.probabilities).map(([k, v]) => (
                  <div key={k} className="flex justify-between font-mono text-[11px]">
                    <span>{k}</span>
                    <span>{(v * 100).toFixed(2)}%</span>
                  </div>
                ))}
              </div>
            )}
            <div className="space-y-1 border-t pt-2">
              <div className="font-semibold text-muted-foreground uppercase text-[10px]">
                Optional Attributes
              </div>
              {detail.attribute_predictions.map((ap) => (
                <div key={ap.attribute_name} className="flex justify-between text-[11px]">
                  <span>{ap.attribute_name}</span>
                  <span className="font-mono">
                    {ap.predicted_value || ap.availability_status}
                  </span>
                </div>
              ))}
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle className="text-sm">Geolocation Evidence</CardTitle>
          </CardHeader>
          <CardContent className="space-y-1.5 text-xs">
            <div className="flex justify-between">
              <span className="text-muted-foreground">Latitude / Longitude:</span>
              <span className="font-mono">
                {detail.latitude !== null && detail.longitude !== null
                  ? `${detail.latitude.toFixed(8)}, ${detail.longitude.toFixed(8)}`
                  : "Unavailable"}
              </span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-muted-foreground">Coordinate Status:</span>
              <StatusBadge status={detail.coordinate_status} />
            </div>
            <div className="flex justify-between">
              <span className="text-muted-foreground">Method:</span>
              <span className="font-mono">{detail.coordinate_method || "—"}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-muted-foreground">Quality Score:</span>
              <span className="font-mono">{detail.coordinate_quality_score?.toFixed(4) ?? "—"}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-muted-foreground">GPS Dispersion:</span>
              <span className="font-mono">{detail.gps_dispersion_meters?.toFixed(2) ?? "—"} m</span>
            </div>
            {geo && (
              <>
                <div className="flex justify-between">
                  <span className="text-muted-foreground">Matched SRT Index:</span>
                  <span className="font-mono">{geo.selected_telemetry_index ?? "—"}</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-muted-foreground">Neighbourhood (±N):</span>
                  <span className="font-mono">±{geo.gps_neighbourhood_size}</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-muted-foreground">Repeat / Cluster Size:</span>
                  <span className="font-mono">
                    {geo.gps_repeat_count} / {geo.gps_cluster_size}
                  </span>
                </div>
              </>
            )}
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle className="text-sm">Source Provenance & Tracks</CardTitle>
          </CardHeader>
          <CardContent className="space-y-1.5 text-xs">
            <div>
              <span className="text-muted-foreground">Supporting Track IDs:</span>{" "}
              <span className="font-mono">{detail.supporting_track_ids.join(", ") || "—"}</span>
            </div>
            <div>
              <span className="text-muted-foreground">Association Status:</span>{" "}
              <StatusBadge status={detail.association_status} />
            </div>
            <div className="truncate font-mono text-[11px]">
              Video: {detail.source_video || "—"}
            </div>
            <div className="truncate font-mono text-[11px]">
              SRT: {detail.source_srt || "—"}
            </div>
            <div className="font-mono text-[11px]">
              Global Frame: #{detail.global_frame_index ?? "—"} | Source Frame: #
              {detail.source_frame_index ?? "—"}
            </div>
            <div className="font-mono text-[11px]">
              Recording TS: {detail.recording_timestamp || "—"}
            </div>
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
