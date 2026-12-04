"use client";

import React, { useCallback, useEffect, useState } from "react";
import { Download, RefreshCw } from "lucide-react";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { StatusBadge } from "@/components/shared/StatusBadge";
import { modelService } from "@/services/model-service";
import type { SystemDiagnostics } from "@/types";

export default function SystemHealthPage() {
  const [diag, setDiag] = useState<SystemDiagnostics | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    try {
      const res = await modelService.getDiagnostics();
      setDiag(res);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Backend unreachable.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void Promise.resolve().then(() => load());
  }, [load]);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-bold tracking-tight">System Health & Diagnostics</h1>
          <p className="text-xs text-muted-foreground">
            Live verification of database, Alembic schema, FFmpeg/FFprobe, disk space, workers, and ML runtimes.
          </p>
        </div>
        <div className="flex gap-2">
          <a href={modelService.getDiagnosticsReportDownloadUrl()} download>
            <Button size="sm" variant="outline">
              <Download className="mr-1.5 h-3.5 w-3.5" /> Download Diagnostic Report
            </Button>
          </a>
          <Button size="sm" onClick={() => void load()} disabled={loading}>
            <RefreshCw className={`mr-1.5 h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} /> Refresh Diagnostics
          </Button>
        </div>
      </div>

      {error && (
        <div className="rounded-md border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700">
          {error}
        </div>
      )}

      {diag && (
        <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-3">
          <Card>
            <CardHeader>
              <CardTitle className="text-sm">Core Backend & Database</CardTitle>
            </CardHeader>
            <CardContent className="space-y-2 text-xs">
              <div className="flex justify-between">
                <span>Backend Connectivity</span>
                <StatusBadge status={diag.backend_connectivity ? "healthy" : "failed"} />
              </div>
              <div className="flex justify-between">
                <span>SQLite Database</span>
                <StatusBadge status={diag.database_connected ? "healthy" : "failed"} />
              </div>
              <div className="flex justify-between">
                <span>Alembic Migration</span>
                <span className="font-mono">{diag.alembic_revision || "none"}</span>
              </div>
              <div className="flex justify-between">
                <span>Background Workers</span>
                <span className="font-mono">{diag.worker_max_threads} worker</span>
              </div>
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle className="text-sm">Video Binaries & Storage</CardTitle>
            </CardHeader>
            <CardContent className="space-y-2 text-xs">
              <div className="flex justify-between">
                <span>FFmpeg Binary</span>
                <StatusBadge status={diag.ffmpeg_available ? "available" : "failed"} />
              </div>
              <div className="flex justify-between">
                <span>FFprobe Binary</span>
                <StatusBadge status={diag.ffprobe_available ? "available" : "failed"} />
              </div>
              <div className="flex justify-between">
                <span>Input / Output Dirs</span>
                <span className="font-mono">
                  {diag.raw_data_dir_accessible ? "OK" : "Err"} /{" "}
                  {diag.output_dir_accessible ? "OK" : "Err"}
                </span>
              </div>
              <div className="flex justify-between">
                <span>Available Disk Space</span>
                <span className="font-mono">
                  {diag.disk_free_gb} GB / {diag.disk_total_gb} GB
                </span>
              </div>
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle className="text-sm">Inference & ML Runtimes</CardTitle>
              <CardDescription className="text-[11px]">
                Device: {diag.resolved_device} (CUDA available: {diag.cuda_available ? "Yes" : "No"})
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-1.5 text-xs">
              <div className="flex justify-between">
                <span>Required Models Ready</span>
                <StatusBadge status={diag.models.inference_ready ? "available" : "blocked"} />
              </div>
              {Object.entries(diag.ml_runtimes).map(([pkg, installed]) => (
                <div key={pkg} className="flex justify-between">
                  <span className="font-mono">{pkg}</span>
                  <StatusBadge status={installed ? "available" : "unavailable"} />
                </div>
              ))}
            </CardContent>
          </Card>
        </div>
      )}
    </div>
  );
}
