"use client";

import React, { useCallback, useEffect, useState } from "react";
import { Save } from "lucide-react";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { modelService } from "@/services/model-service";
import type { SystemSettingsResponse } from "@/types";

export default function SettingsPage() {
  const [data, setData] = useState<SystemSettingsResponse | null>(null);
  const [form, setForm] = useState<SystemSettingsResponse["runtime_configurable"] | null>(null);
  const [saving, setSaving] = useState(false);
  const [msg, setMsg] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    try {
      const res = await modelService.getSettings();
      setData(res);
      setForm(res.runtime_configurable);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load backend settings.");
    }
  }, []);

  useEffect(() => {
    void Promise.resolve().then(() => load());
  }, [load]);

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!form) return;
    setSaving(true);
    setError(null);
    setMsg(null);
    try {
      const updated = await modelService.updateSettings(form);
      setData(updated);
      setForm(updated.runtime_configurable);
      setMsg("Runtime settings updated in active backend process.");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to update settings.");
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold tracking-tight">System Settings</h1>
        <p className="text-xs text-muted-foreground">
          Backend configuration loaded directly from FastAPI settings. Read-only paths require .env update and backend restart.
        </p>
      </div>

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

      {form && (
        <form onSubmit={handleSave} className="space-y-4">
          <Card>
            <CardHeader className="flex flex-row items-center justify-between">
              <div>
                <CardTitle className="text-base">Runtime-Configurable Parameters</CardTitle>
                <CardDescription className="text-xs">
                  Processing, inference, geolocation, and Excel export defaults
                </CardDescription>
              </div>
              <Button type="submit" size="sm" disabled={saving}>
                <Save className="mr-1.5 h-3.5 w-3.5" />
                {saving ? "Saving..." : "Save Runtime Settings"}
              </Button>
            </CardHeader>
            <CardContent className="grid gap-3 text-xs sm:grid-cols-2 lg:grid-cols-4">
              <div>
                <label className="mb-1 block font-medium">Inference Device</label>
                <select
                  value={form.inference_device}
                  onChange={(e) => setForm({ ...form, inference_device: e.target.value })}
                  className="w-full rounded border bg-background px-2 py-1.5"
                >
                  <option value="cpu">cpu</option>
                  <option value="cuda">cuda</option>
                  <option value="auto">auto</option>
                </select>
              </div>
              <div>
                <label className="mb-1 block font-medium">Frame Sample Interval</label>
                <input
                  type="number"
                  min={1}
                  value={form.frame_sample_interval}
                  onChange={(e) =>
                    setForm({ ...form, frame_sample_interval: Math.max(1, Number(e.target.value) || 1) })
                  }
                  className="w-full rounded border bg-background px-2 py-1.5"
                />
              </div>
              <div>
                <label className="mb-1 block font-medium">Video Merge Fallback</label>
                <select
                  value={form.video_merge_fallback_strategy}
                  onChange={(e) =>
                    setForm({
                      ...form,
                      video_merge_fallback_strategy: e.target.value as "fail" | "reencode",
                    })
                  }
                  className="w-full rounded border bg-background px-2 py-1.5"
                >
                  <option value="fail">fail (strict lossless)</option>
                  <option value="reencode">reencode</option>
                </select>
              </div>
              <div>
                <label className="mb-1 block font-medium">Sync Tolerance (ms)</label>
                <input
                  type="number"
                  min={1}
                  value={form.sync_tolerance_ms}
                  onChange={(e) =>
                    setForm({ ...form, sync_tolerance_ms: Number(e.target.value) || 50 })
                  }
                  className="w-full rounded border bg-background px-2 py-1.5"
                />
              </div>
              <div>
                <label className="mb-1 block font-medium">Session Temporal Gap (s)</label>
                <input
                  type="number"
                  min={1}
                  value={form.session_max_temporal_gap_seconds}
                  onChange={(e) =>
                    setForm({
                      ...form,
                      session_max_temporal_gap_seconds: Number(e.target.value) || 120,
                    })
                  }
                  className="w-full rounded border bg-background px-2 py-1.5"
                />
              </div>
              <div>
                <label className="mb-1 block font-medium">Session Spatial Gap (m)</label>
                <input
                  type="number"
                  min={1}
                  value={form.session_max_spatial_gap_meters}
                  onChange={(e) =>
                    setForm({
                      ...form,
                      session_max_spatial_gap_meters: Number(e.target.value) || 500,
                    })
                  }
                  className="w-full rounded border bg-background px-2 py-1.5"
                />
              </div>
              <div>
                <label className="mb-1 block font-medium">
                  Detection Confidence Threshold ({Math.round((form.detection_confidence_threshold ?? 0.6) * 100)}% / {(form.detection_confidence_threshold ?? 0.6).toFixed(2)})
                </label>
                <input
                  type="number"
                  step="0.05"
                  min={0.25}
                  max={0.95}
                  value={form.detection_confidence_threshold}
                  onChange={(e) =>
                    setForm({
                      ...form,
                      detection_confidence_threshold: Number(e.target.value),
                    })
                  }
                  className="w-full rounded border bg-background px-2 py-1.5"
                />
              </div>
              <div>
                <label className="mb-1 block font-medium">Classification Min Conf</label>
                <input
                  type="number"
                  step="0.05"
                  min={0}
                  max={1}
                  value={form.classification_min_confidence}
                  onChange={(e) =>
                    setForm({
                      ...form,
                      classification_min_confidence: Number(e.target.value),
                    })
                  }
                  className="w-full rounded border bg-background px-2 py-1.5"
                />
              </div>
              <div>
                <label className="mb-1 block font-medium">GPS Neighbourhood (±N)</label>
                <input
                  type="number"
                  min={1}
                  max={120}
                  value={form.gps_neighbourhood_frames}
                  onChange={(e) =>
                    setForm({
                      ...form,
                      gps_neighbourhood_frames: Math.max(1, Number(e.target.value) || 6),
                    })
                  }
                  className="w-full rounded border bg-background px-2 py-1.5"
                />
              </div>
              <div>
                <label className="mb-1 block font-medium">GPS Cluster Radius (m)</label>
                <input
                  type="number"
                  min={0.5}
                  step="0.5"
                  value={form.gps_cluster_radius_meters}
                  onChange={(e) =>
                    setForm({
                      ...form,
                      gps_cluster_radius_meters: Number(e.target.value) || 5,
                    })
                  }
                  className="w-full rounded border bg-background px-2 py-1.5"
                />
              </div>
              <div>
                <label className="mb-1 block font-medium">Top-View Min Suitability</label>
                <input
                  type="number"
                  min={0}
                  max={1}
                  step="0.05"
                  value={form.top_view_min_suitability_score}
                  onChange={(e) =>
                    setForm({
                      ...form,
                      top_view_min_suitability_score: Number(e.target.value),
                    })
                  }
                  className="w-full rounded border bg-background px-2 py-1.5"
                />
              </div>
              <div>
                <label className="mb-1 block font-medium">Excel Thumbnail Size (W×H)</label>
                <div className="flex gap-1.5">
                  <input
                    type="number"
                    min={40}
                    max={600}
                    value={form.excel_thumbnail_width}
                    onChange={(e) =>
                      setForm({ ...form, excel_thumbnail_width: Number(e.target.value) || 160 })
                    }
                    className="w-1/2 rounded border bg-background px-2 py-1.5"
                  />
                  <input
                    type="number"
                    min={40}
                    max={600}
                    value={form.excel_thumbnail_height}
                    onChange={(e) =>
                      setForm({ ...form, excel_thumbnail_height: Number(e.target.value) || 120 })
                    }
                    className="w-1/2 rounded border bg-background px-2 py-1.5"
                  />
                </div>
              </div>
            </CardContent>
          </Card>
        </form>
      )}

      {data && (
        <Card>
          <CardHeader>
            <CardTitle className="text-base">Read-Only System Paths & Environment</CardTitle>
            <CardDescription className="text-xs">
              Configured via .env (requires application restart to change)
            </CardDescription>
          </CardHeader>
          <CardContent className="grid gap-2 font-mono text-[11px] sm:grid-cols-2">
            {Object.entries(data.read_only).map(([k, v]) => (
              <div key={k} className="flex justify-between gap-2 rounded border bg-muted/20 px-2.5 py-1.5">
                <span className="text-muted-foreground">{k}</span>
                <span className="truncate font-semibold">{String(v)}</span>
              </div>
            ))}
          </CardContent>
        </Card>
      )}
    </div>
  );
}
