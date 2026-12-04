"use client";

import React from "react";

export interface CoordinatePoint {
  id: string;
  label: string;
  latitude: number;
  longitude: number;
  category: string; // e.g. 11kv_pole | 33kv_pole | dtc | lt_pole | gps_sample | selected
  status?: string; // estimated | verified | requires_review
  inCluster?: boolean;
}

const COLOR_MAP: Record<string, string> = {
  "11kv_pole": "#2563eb",
  "33kv_pole": "#7c3aed",
  dtc: "#0d9488",
  lt_pole: "#ea580c",
  selected: "#dc2626",
  gps_sample: "#64748b",
};

export function CoordinatePlot({
  points,
  onSelect,
  title = "Offline Geographic Coordinate Plot (WGS84)",
  height = 280,
}: {
  points: CoordinatePoint[];
  onSelect?: (point: CoordinatePoint) => void;
  title?: string;
  height?: number;
}) {
  const valid = points.filter(
    (p) =>
      Number.isFinite(p.latitude) &&
      Number.isFinite(p.longitude) &&
      !(Math.abs(p.latitude) < 1e-7 && Math.abs(p.longitude) < 1e-7)
  );

  if (valid.length === 0) {
    return (
      <div className="flex h-48 items-center justify-center rounded-lg border border-dashed bg-muted/30 text-xs text-muted-foreground">
        No valid WGS84 coordinates available to plot.
      </div>
    );
  }

  const lats = valid.map((p) => p.latitude);
  const lons = valid.map((p) => p.longitude);
  const minLat = Math.min(...lats);
  const maxLat = Math.max(...lats);
  const minLon = Math.min(...lons);
  const maxLon = Math.max(...lons);

  const spanLat = Math.max(maxLat - minLat, 0.0001);
  const spanLon = Math.max(maxLon - minLon, 0.0001);
  const pad = 34;
  const width = 560;

  const projectX = (lon: number) =>
    pad + ((lon - minLon) / spanLon) * (width - pad * 2);
  const projectY = (lat: number) =>
    height - pad - ((lat - minLat) / spanLat) * (height - pad * 2);

  return (
    <div className="rounded-lg border bg-card p-3">
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
        <span className="text-xs font-semibold text-foreground">{title}</span>
        <span className="text-[11px] text-muted-foreground">
          {valid.length} coordinate{valid.length === 1 ? "" : "s"} (offline local projection, no external tiles)
        </span>
      </div>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full rounded border bg-slate-50 dark:bg-slate-900/50"
        style={{ height }}
      >
        {/* Grid lines */}
        {[0.25, 0.5, 0.75].map((t) => (
          <g key={t}>
            <line
              x1={pad}
              y1={pad + t * (height - pad * 2)}
              x2={width - pad}
              y2={pad + t * (height - pad * 2)}
              stroke="#cbd5e1"
              strokeDasharray="3 3"
              strokeWidth={0.8}
            />
            <line
              x1={pad + t * (width - pad * 2)}
              y1={pad}
              x2={pad + t * (width - pad * 2)}
              y2={height - pad}
              stroke="#cbd5e1"
              strokeDasharray="3 3"
              strokeWidth={0.8}
            />
          </g>
        ))}

        {/* Axis bounds */}
        <text x={8} y={16} fontSize="10" fill="#64748b">
          Lat {maxLat.toFixed(6)}
        </text>
        <text x={8} y={height - 8} fontSize="10" fill="#64748b">
          Lat {minLat.toFixed(6)} | Lon {minLon.toFixed(6)} → {maxLon.toFixed(6)}
        </text>

        {valid.map((pt) => {
          const cx = projectX(pt.longitude);
          const cy = projectY(pt.latitude);
          const fill = COLOR_MAP[pt.category] || "#1e3a5f";
          const isSelected = pt.category === "selected";
          const isVerified = pt.status === "verified";
          const isReview = pt.status === "requires_review";

          return (
            <g
              key={pt.id}
              className={onSelect ? "cursor-pointer" : undefined}
              onClick={() => onSelect?.(pt)}
            >
              {isReview && (
                <circle
                  cx={cx}
                  cy={cy}
                  r={10}
                  fill="none"
                  stroke="#d97706"
                  strokeWidth={1.6}
                  strokeDasharray="2 2"
                />
              )}
              {isVerified && (
                <circle
                  cx={cx}
                  cy={cy}
                  r={9}
                  fill="none"
                  stroke="#059669"
                  strokeWidth={1.8}
                />
              )}
              <circle
                cx={cx}
                cy={cy}
                r={isSelected ? 7 : pt.inCluster ? 5.5 : 4.5}
                fill={fill}
                stroke="#ffffff"
                strokeWidth={1.5}
              >
                <title>
                  {`${pt.label} (${pt.category}) — ${pt.latitude.toFixed(6)}, ${pt.longitude.toFixed(6)}${pt.status ? ` [${pt.status}]` : ""}`}
                </title>
              </circle>
              {(isSelected || valid.length <= 20) && (
                <text
                  x={cx + 8}
                  y={cy + 3}
                  fontSize="10"
                  fill="currentColor"
                  className="text-slate-700 dark:text-slate-200"
                >
                  {pt.label}
                </text>
              )}
            </g>
          );
        })}
      </svg>
    </div>
  );
}
