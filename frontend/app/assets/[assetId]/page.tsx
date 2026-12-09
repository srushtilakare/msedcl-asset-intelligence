"use client";

import React, { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import { useParams } from "next/navigation";
import { ArrowLeft } from "lucide-react";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { StatusBadge } from "@/components/shared/StatusBadge";
import { assetService } from "@/services/asset-service";
import { exportService } from "@/services/export-service";
import { processingService } from "@/services/processing-service";
import type { PhysicalAssetDetail, ScannedImageItem } from "@/types";

export default function AssetDetailPage() {
  const params = useParams<{ assetId: string }>();
  const assetId = params.assetId;
  const [detail, setDetail] = useState<PhysicalAssetDetail | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [missingViews, setMissingViews] = useState<Record<string, boolean>>({});
  const [scanImages, setScanImages] = useState<ScannedImageItem[]>([]);
  const [selTopPath, setSelTopPath] = useState("");
  const [selFullPath, setSelFullPath] = useState("");
  const [selFrontPath, setSelFrontPath] = useState("");
  const [savingAssoc, setSavingAssoc] = useState(false);
  const [assocMsg, setAssocMsg] = useState<string | null>(null);

  const load = useCallback(async () => {
    try {
      const res = await assetService.getAssetDetails(assetId);
      setDetail(res);
      setError(null);
      const cp = (res.coordinate_provenance || {}) as Record<string, unknown>;
      if (res.source_type === "geotagged_images" && cp.image_processing_mode === "multi_view_dji_images") {
        processingService
          .getInputValidation(res.survey_run_id)
          .then((man) => setScanImages(man.images || []))
          .catch(() => {});
      }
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
  const frontObs = detail.selected_observations.find((o) => o.view_type === "front_view");
  const fullObs = detail.selected_observations.find((o) => o.view_type === "full_view");
  const clsObs = detail.selected_observations.find((o) => o.view_type === "classification_view");
  const geo = detail.geolocation_estimates[0];
  const cls = detail.classification_results[0];
  const cp = (detail.coordinate_provenance || {}) as Record<string, unknown>;
  const isMultiView =
    detail.source_type === "geotagged_images" && cp.image_processing_mode === "multi_view_dji_images";
  const memberScores = Array.isArray(cp.member_scores)
    ? (cp.member_scores as Array<Record<string, unknown>>)
    : [];

  const handleSaveMultiViewCorrection = async (andRegen: boolean) => {
    if (!selTopPath && !selFullPath && !selFrontPath) {
      setAssocMsg("Select at least one replacement view image before saving.");
      return;
    }
    setSavingAssoc(true);
    setAssocMsg(null);
    try {
      await assetService.submitReview(detail.id, {
        reviewer: "engineer",
        decision: "corrected",
        ...(selTopPath ? { reviewed_top_view_image_path: selTopPath } : {}),
        ...(selFullPath ? { reviewed_full_view_image_path: selFullPath } : {}),
        ...(selFrontPath ? { reviewed_front_view_image_path: selFrontPath } : {}),
        notes: "Updated multi-view DJI image association from asset dossier.",
      });
      if (andRegen) {
        await exportService.regenerateExports(detail.survey_run_id, "draft_include_proposed");
        setAssocMsg("Saved image association override and regenerated Excel/ZIP exports without rerunning inference.");
      } else {
        setAssocMsg("Saved image association override.");
      }
      setMissingViews({});
      await load();
    } catch (e) {
      setAssocMsg(e instanceof Error ? e.message : "Failed to update image association.");
    } finally {
      setSavingAssoc(false);
    }
  };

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

      {/* Independent Top-View, Full-View, Front-View & Classification-Crop Observation Cards */}
      {isMultiView ? (
        <div className="space-y-4">
          <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-4">
            <Card>
              <CardHeader>
                <CardTitle className="text-sm">Front View (Supporting)</CardTitle>
                <CardDescription className="text-[11px] font-mono">
                  {String(cp.front_view_filename || frontObs?.evidence?.original_filename || "Missing")}
                </CardDescription>
              </CardHeader>
              <CardContent className="space-y-2 text-xs">
                {missingViews.front_view || !frontObs ? (
                  <div className="flex aspect-video w-full items-center justify-center rounded border bg-muted/40 p-3 text-center text-xs text-muted-foreground">
                    Front-view image missing or unassigned.
                  </div>
                ) : (
                  <img
                    src={assetService.getAssetImageUrl(detail.id, "front_view")}
                    alt={`${detail.asset_code} front view`}
                    onError={() => setMissingViews((prev) => ({ ...prev, front_view: true }))}
                    className="aspect-video w-full rounded border bg-muted object-contain"
                  />
                )}
                <div className="font-mono text-[11px] text-muted-foreground">
                  Score: {frontObs?.suitability_score?.toFixed(3) ?? "—"}
                </div>
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <CardTitle className="text-sm">Top View (GPS Source)</CardTitle>
                <CardDescription className="text-[11px] font-mono">
                  {String(cp.top_view_filename || topObs?.evidence?.original_filename || "Missing")}
                </CardDescription>
              </CardHeader>
              <CardContent className="space-y-2 text-xs">
                {missingViews.top_view || !detail.top_view_image_path ? (
                  <div className="flex aspect-video w-full items-center justify-center rounded border bg-muted/40 p-3 text-center text-xs text-muted-foreground">
                    Top-view image missing; coordinates left blank.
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
                  Pitch: {cp.top_view_gimbal_pitch !== undefined && cp.top_view_gimbal_pitch !== null ? `${String(cp.top_view_gimbal_pitch)}°` : "—"} · GPS:{" "}
                  {detail.latitude !== null && detail.longitude !== null
                    ? `${detail.latitude.toFixed(8)}, ${detail.longitude.toFixed(8)}`
                    : "Blank"}
                </div>
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <CardTitle className="text-sm">Full View (Original Exported)</CardTitle>
                <CardDescription className="text-[11px] font-mono">
                  {String(cp.full_view_filename || detail.source_image_filename || "Missing")}
                </CardDescription>
              </CardHeader>
              <CardContent className="space-y-2 text-xs">
                {missingViews.full_view || !fullObs ? (
                  <div className="flex aspect-video w-full items-center justify-center rounded border bg-muted/40 p-3 text-center text-xs text-muted-foreground">
                    Original full-view image missing.
                  </div>
                ) : (
                  <img
                    src={assetService.getAssetImageUrl(detail.id, "full_view")}
                    alt={`${detail.asset_code} full view`}
                    onError={() => setMissingViews((prev) => ({ ...prev, full_view: true }))}
                    className="aspect-video w-full rounded border bg-muted object-contain"
                  />
                )}
                <div className="font-mono text-[11px] text-muted-foreground">
                  Score: {fullObs?.suitability_score?.toFixed(3) ?? "—"} · Det Conf: {detail.detection_confidence?.toFixed(3) ?? "—"}
                </div>
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <CardTitle className="text-sm">Internal Detection Crop</CardTitle>
                <CardDescription className="text-[11px]">
                  Cropped intended pole input for classification (not exported in Excel)
                </CardDescription>
              </CardHeader>
              <CardContent className="space-y-2 text-xs">
                {missingViews.classification_view || !detail.classification_image_path ? (
                  <div className="flex aspect-video w-full items-center justify-center rounded border bg-muted/40 p-3 text-center text-xs text-muted-foreground">
                    Classification crop unavailable.
                  </div>
                ) : (
                  <img
                    src={assetService.getAssetImageUrl(detail.id, "classification_view")}
                    alt={`${detail.asset_code} classification crop`}
                    onError={() => setMissingViews((prev) => ({ ...prev, classification_view: true }))}
                    className="aspect-video w-full rounded border bg-muted object-contain"
                  />
                )}
                <div className="font-mono text-[11px] text-muted-foreground">
                  Class: {detail.predicted_class || "—"} | Mat: {detail.pole_material || "Unavailable"}
                </div>
              </CardContent>
            </Card>
          </div>

          <Card>
            <CardHeader>
              <CardTitle className="text-sm">Multi-View Association Evidence & Manual View Reassignment</CardTitle>
              <CardDescription className="text-xs">
                Status: {String(cp.multi_view_association_status || detail.association_status)} · Mean Score:{" "}
                {typeof cp.mean_association_score === "number" ? cp.mean_association_score.toFixed(3) : "—"}
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-3 text-xs">
              {memberScores.length > 0 && (
                <div className="overflow-x-auto rounded border">
                  <table className="w-full text-left text-[11px] font-mono">
                    <thead className="border-b bg-muted text-muted-foreground">
                      <tr>
                        <th className="p-1.5">Image</th>
                        <th className="p-1.5">Composite</th>
                        <th className="p-1.5">Temporal</th>
                        <th className="p-1.5">Sequence</th>
                        <th className="p-1.5">Spatial</th>
                        <th className="p-1.5">Orientation</th>
                        <th className="p-1.5">Visual</th>
                        <th className="p-1.5">Structural</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y">
                      {memberScores.map((ms, idx) => (
                        <tr key={idx}>
                          <td className="p-1.5">{String(ms.filename || "—")}</td>
                          <td className="p-1.5 font-bold">{Number(ms.composite_score ?? 0).toFixed(3)}</td>
                          <td className="p-1.5">{Number(ms.temporal_consistency ?? 0).toFixed(3)}</td>
                          <td className="p-1.5">{Number(ms.capture_sequence_consistency ?? 0).toFixed(3)}</td>
                          <td className="p-1.5">{Number(ms.spatial_consistency ?? 0).toFixed(3)}</td>
                          <td className="p-1.5">{Number(ms.camera_orientation_consistency ?? 0).toFixed(3)}</td>
                          <td className="p-1.5">{Number(ms.visual_similarity ?? 0).toFixed(3)}</td>
                          <td className="p-1.5">{Number(ms.pole_structural_consistency ?? 0).toFixed(3)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}

              {scanImages.length > 0 && (
                <div className="space-y-2 rounded border bg-muted/20 p-3">
                  <div className="font-semibold">Correct Multi-View Image Associations (No Inference Rerun)</div>
                  <div className="grid gap-2 sm:grid-cols-3">
                    <div>
                      <label className="mb-1 block text-[11px]">Reassign Full View</label>
                      <select
                        value={selFullPath}
                        onChange={(e) => setSelFullPath(e.target.value)}
                        className="w-full rounded border bg-background px-2 py-1 text-xs"
                      >
                        <option value="">Keep current ({String(cp.full_view_filename || "none")})</option>
                        {scanImages.map((si) => (
                          <option key={si.file_path} value={si.file_path}>
                            {si.filename}
                          </option>
                        ))}
                      </select>
                    </div>
                    <div>
                      <label className="mb-1 block text-[11px]">Reassign Top View (GPS)</label>
                      <select
                        value={selTopPath}
                        onChange={(e) => setSelTopPath(e.target.value)}
                        className="w-full rounded border bg-background px-2 py-1 text-xs"
                      >
                        <option value="">Keep current ({String(cp.top_view_filename || "none")})</option>
                        {scanImages.map((si) => (
                          <option key={si.file_path} value={si.file_path}>
                            {si.filename}
                          </option>
                        ))}
                      </select>
                    </div>
                    <div>
                      <label className="mb-1 block text-[11px]">Reassign Front View</label>
                      <select
                        value={selFrontPath}
                        onChange={(e) => setSelFrontPath(e.target.value)}
                        className="w-full rounded border bg-background px-2 py-1 text-xs"
                      >
                        <option value="">Keep current ({String(cp.front_view_filename || "none")})</option>
                        {scanImages.map((si) => (
                          <option key={si.file_path} value={si.file_path}>
                            {si.filename}
                          </option>
                        ))}
                      </select>
                    </div>
                  </div>
                  <div className="flex flex-wrap items-center gap-2 pt-1">
                    <Button size="xs" variant="outline" disabled={savingAssoc} onClick={() => void handleSaveMultiViewCorrection(false)}>
                      Save Association
                    </Button>
                    <Button size="xs" disabled={savingAssoc} onClick={() => void handleSaveMultiViewCorrection(true)}>
                      {savingAssoc ? "Saving..." : "Save & Regenerate Exports"}
                    </Button>
                    {assocMsg && <span className="text-[11px] text-emerald-700">{assocMsg}</span>}
                  </div>
                </div>
              )}
            </CardContent>
          </Card>
        </div>
      ) : (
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
      )}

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
