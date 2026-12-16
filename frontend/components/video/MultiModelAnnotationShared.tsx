"use client";

import React from "react";
import type {
  CategoryColorLegendItem,
  ModelStatusSummaryItem,
  TrackClassificationMetrics,
} from "@/types";

export interface AnnotationLayerState {
  boxes: boolean;
  ids: boolean;
  detectionConfidence: boolean;
  electrical: boolean;
  material: boolean;
}

export const DEFAULT_ANNOTATION_LAYERS: AnnotationLayerState = {
  boxes: true,
  ids: true,
  detectionConfidence: true,
  electrical: true,
  material: true,
};

export const DEFAULT_CATEGORY_LEGEND: CategoryColorLegendItem[] = [
  { key: "11kv_pole", label: "11kV", color_name: "Green", hex: "#22c55e" },
  { key: "33kv_pole", label: "33kV", color_name: "Yellow", hex: "#f5cd08" },
  { key: "lt_pole", label: "LT", color_name: "Blue", hex: "#3b82f6" },
  { key: "dtc", label: "DTC", color_name: "Purple", hex: "#a855f7" },
  { key: "pending", label: "Pending / Unclassified", color_name: "Grey", hex: "#a0a0a0" },
];

export function getCategoryHex(predictedClass: string | null | undefined): string {
  const norm = (predictedClass || "").trim().toLowerCase();
  if (norm === "11kv_pole" || norm === "11kv") return "#22c55e";
  if (norm === "33kv_pole" || norm === "33kv") return "#f5cd08";
  if (norm === "lt_pole" || norm === "lt") return "#3b82f6";
  if (norm === "dtc") return "#a855f7";
  return "#a0a0a0";
}

export function formatCategoryDisplay(
  predictedClass: string | null | undefined,
  status?: string | null
): string {
  if (!predictedClass) {
    if (status === "unavailable" || status === "error") return "Unavailable";
    if (status === "needs_review") return "Needs Review";
    return "Pending";
  }
  const norm = predictedClass.trim().toLowerCase();
  if (norm === "11kv_pole" || norm === "11kv") return "11kV";
  if (norm === "33kv_pole" || norm === "33kv") return "33kV";
  if (norm === "lt_pole" || norm === "lt") return "LT";
  if (norm === "dtc") return "DTC";
  if (norm === "pending" || norm === "unclassified" || norm === "electrical_pole") return "Pending";
  return predictedClass.toUpperCase();
}

export function formatMaterialDisplay(
  poleMaterial: string | null | undefined,
  status?: string | null
): string {
  if (!poleMaterial) {
    if (status === "unavailable") return "Unavailable";
    if (status === "needs_review") return "Needs Review";
    return "Pending";
  }
  return poleMaterial.trim().toUpperCase();
}

export function formatConfidencePct(conf: number | null | undefined): string {
  if (typeof conf !== "number" || !Number.isFinite(conf)) return "—";
  return `${(conf * 100).toFixed(1)}%`;
}

export function CategoryColorLegend({
  items,
}: {
  items?: CategoryColorLegendItem[];
}) {
  const legend = items && items.length > 0 ? items : DEFAULT_CATEGORY_LEGEND;
  return (
    <div className="flex flex-wrap items-center gap-2 rounded-md border bg-muted/20 px-2.5 py-1.5 text-[11px]">
      <span className="font-semibold text-muted-foreground">Category Legend:</span>
      {legend.map((item) => (
        <span key={item.key} className="inline-flex items-center gap-1.5">
          <span
            className="inline-block h-2.5 w-2.5 rounded-sm border border-black/20"
            style={{ backgroundColor: item.hex }}
          />
          <span>
            {item.label} <span className="text-muted-foreground">({item.color_name})</span>
          </span>
        </span>
      ))}
    </div>
  );
}

export function ModelStatusesStrip({
  modelStatuses,
  classificationMetrics,
}: {
  modelStatuses?: Record<string, ModelStatusSummaryItem>;
  classificationMetrics?: TrackClassificationMetrics;
}) {
  const entries = [
    { key: "pole_detector", label: "Detection (RT-DETR)" },
    { key: "pole_classifier", label: "Electrical (ConvNeXt-Tiny)" },
    { key: "pole_material", label: "Material (ConvNeXtV2-L)" },
  ];
  const hasModels = modelStatuses && Object.keys(modelStatuses).length > 0;
  if (!hasModels && !classificationMetrics) return null;

  return (
    <div className="flex flex-wrap items-center justify-between gap-2 rounded-md border bg-muted/25 px-2.5 py-1.5 text-[11px]">
      {hasModels && (
        <div className="flex flex-wrap items-center gap-2">
          <span className="font-semibold text-muted-foreground">Models:</span>
          {entries.map((e) => {
            const m = modelStatuses?.[e.key];
            if (!m) return null;
            const avail = m.status === "available";
            const unverified = m.mapping_verified === false && avail;
            const badgeCls = !avail
              ? "border-slate-300 bg-slate-100 text-slate-700"
              : unverified
                ? "border-amber-300 bg-amber-50 text-amber-800"
                : "border-emerald-300 bg-emerald-50 text-emerald-800";
            return (
              <span
                key={e.key}
                className={`inline-flex items-center gap-1 rounded border px-1.5 py-0.5 font-mono text-[10px] ${badgeCls}`}
              >
                <span className="font-semibold">{e.label}:</span>
                <span>{m.readiness_state || m.status}</span>
              </span>
            );
          })}
        </div>
      )}
      {classificationMetrics && (
        <div className="flex flex-wrap items-center gap-2 font-mono text-[10px] text-muted-foreground">
          <span>Elec Calls: {classificationMetrics.electrical_invocations ?? 0}</span>
          <span>Mat Calls: {classificationMetrics.material_invocations ?? 0}</span>
          <span>Cache Hits: {classificationMetrics.cache_hits ?? 0}</span>
          {(classificationMetrics.reclassifications ?? 0) > 0 && (
            <span>Upgraded Views: {classificationMetrics.reclassifications}</span>
          )}
        </div>
      )}
    </div>
  );
}

export function AnnotationLayerToggles({
  layers,
  onChange,
  title = "Annotation Layers:",
}: {
  layers: AnnotationLayerState;
  onChange: (next: AnnotationLayerState) => void;
  title?: string;
}) {
  const toggles: Array<{ key: keyof AnnotationLayerState; label: string }> = [
    { key: "boxes", label: "Boxes" },
    { key: "ids", label: "Track / Asset ID" },
    { key: "detectionConfidence", label: "Det Conf" },
    { key: "electrical", label: "Electrical" },
    { key: "material", label: "Material" },
  ];

  return (
    <div className="flex flex-wrap items-center gap-2.5 text-[11px]">
      <span className="font-semibold text-muted-foreground">{title}</span>
      {toggles.map((t) => (
        <label key={t.key} className="inline-flex cursor-pointer items-center gap-1 select-none">
          <input
            type="checkbox"
            checked={layers[t.key]}
            onChange={(e) => onChange({ ...layers, [t.key]: e.target.checked })}
            className="h-3.5 w-3.5 rounded border"
          />
          <span>{t.label}</span>
        </label>
      ))}
    </div>
  );
}
