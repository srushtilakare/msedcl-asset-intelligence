"use client";

import React, { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import {
  Activity,
  AlertTriangle,
  Building2,
  Cpu,
  FolderPlus,
  GitBranch,
  PlayCircle,
  RadioTower,
  RefreshCw,
  Route,
} from "lucide-react";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { StatusBadge } from "@/components/shared/StatusBadge";
import { EmptyState } from "@/components/shared/EmptyState";
import { surveyService } from "@/services/survey-service";
import type { DashboardSummary } from "@/types";

export default function DashboardPage() {
  const [data, setData] = useState<DashboardSummary | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    try {
      const res = await surveyService.getDashboard();
      setData(res);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to connect to backend.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    let cancelled = false;
    surveyService
      .getDashboard()
      .then((res) => {
        if (!cancelled) {
          setData(res);
          setError(null);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : "Failed to connect to backend.");
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const latestSurvey = data?.recent_surveys?.[0];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-bold tracking-tight">Operations Dashboard</h1>
          <p className="text-xs text-muted-foreground">
            Live infrastructure survey hierarchy, processing jobs, and model readiness from backend SQLite state.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <Link href="/substations?create=1">
            <Button size="sm">
              <Building2 className="mr-1.5 h-3.5 w-3.5" /> Add Substation
            </Button>
          </Link>
          <Link href="/surveys?create=1">
            <Button size="sm" variant="outline">
              <FolderPlus className="mr-1.5 h-3.5 w-3.5" /> Create Survey
            </Button>
          </Link>
          {latestSurvey && (
            <Link href={`/surveys/${latestSurvey.survey_id}`}>
              <Button size="sm" variant="outline">
                <Route className="mr-1.5 h-3.5 w-3.5" /> Open Recent Survey
              </Button>
            </Link>
          )}
          <Link href="/models">
            <Button size="sm" variant="outline">
              <Cpu className="mr-1.5 h-3.5 w-3.5" /> Check Models
            </Button>
          </Link>
          <Link href="/processing">
            <Button size="sm" variant="outline">
              <PlayCircle className="mr-1.5 h-3.5 w-3.5" /> Processing Jobs
            </Button>
          </Link>
          <Button size="sm" variant="ghost" onClick={() => void load()} disabled={loading}>
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
          </Button>
        </div>
      </div>

      {error && (
        <div className="flex items-center justify-between rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-xs text-red-800 dark:border-red-900 dark:bg-red-950/40 dark:text-red-200">
          <div className="flex items-center gap-2">
            <AlertTriangle className="h-4 w-4 shrink-0" />
            <span>Backend connection error: {error}</span>
          </div>
          <Button size="xs" variant="outline" onClick={() => void load()}>
            Retry
          </Button>
        </div>
      )}

      {/* Primary KPI Grid */}
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <Card size="sm">
          <CardHeader className="pb-1">
            <CardDescription className="text-xs">Substations & Feeders</CardDescription>
            <CardTitle className="text-2xl font-bold tabular-nums">
              {data ? `${data.counts.substations} / ${data.counts.feeders}` : "—"}
            </CardTitle>
          </CardHeader>
          <CardContent className="text-[11px] text-muted-foreground">
            {data
              ? `${data.counts.ht_workspaces} HT & ${data.counts.lt_workspaces} LT workspaces`
              : "Loading workspace hierarchy..."}
          </CardContent>
        </Card>

        <Card size="sm">
          <CardHeader className="pb-1">
            <CardDescription className="text-xs">Survey Runs</CardDescription>
            <CardTitle className="text-2xl font-bold tabular-nums">
              {data ? data.counts.survey_runs : "—"}
            </CardTitle>
          </CardHeader>
          <CardContent className="text-[11px] text-muted-foreground">
            {data
              ? `${data.counts.active_jobs} active · ${data.counts.completed_jobs} completed · ${data.counts.failed_or_blocked_jobs} failed/blocked`
              : "Loading job counters..."}
          </CardContent>
        </Card>

        <Card size="sm">
          <CardHeader className="pb-1">
            <CardDescription className="text-xs">Identified Physical Assets</CardDescription>
            <CardTitle className="text-2xl font-bold tabular-nums">
              {data ? data.counts.identified_assets : "—"}
            </CardTitle>
          </CardHeader>
          <CardContent className="text-[11px] text-muted-foreground">
            {data
              ? `${data.counts.review_required_assets} requiring engineering review`
              : "Loading asset inventory..."}
          </CardContent>
        </Card>

        <Card size="sm">
          <CardHeader className="pb-1">
            <CardDescription className="text-xs">System & Model Readiness</CardDescription>
            <div className="flex items-center gap-2 pt-0.5">
              <StatusBadge status={data?.system.backend_status || "pending"} />
              <StatusBadge
                status={data?.system.model_inference_ready ? "available" : "blocked"}
              />
            </div>
          </CardHeader>
          <CardContent className="text-[11px] text-muted-foreground">
            {data
              ? `FFmpeg: ${data.system.ffmpeg_available ? "OK" : "Missing"} · FFprobe: ${
                  data.system.ffprobe_available ? "OK" : "Missing"
                } · Device: ${data.system.resolved_device}`
              : "Checking dependencies..."}
          </CardContent>
        </Card>
      </div>

      {data && !data.system.model_inference_ready && (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-amber-300 bg-amber-50 px-4 py-3 text-xs text-amber-900 dark:border-amber-800 dark:bg-amber-950/30 dark:text-amber-200">
          <div className="flex items-center gap-2">
            <AlertTriangle className="h-4 w-4 shrink-0 text-amber-600" />
            <span>
              <strong>Inference Blocked:</strong> Required models unavailable (
              {data.system.required_models_missing.join(", ")}). Preparation-only workflows remain fully operational.
            </span>
          </div>
          <Link href="/models">
            <Button size="xs" variant="outline">
              Inspect Model Requirements
            </Button>
          </Link>
        </div>
      )}

      {/* Recent Survey Activity & System Summary */}
      <div className="grid gap-4 lg:grid-cols-3">
        <Card className="lg:col-span-2">
          <CardHeader>
            <CardTitle className="text-base">Recent Survey Runs</CardTitle>
            <CardDescription className="text-xs">
              Latest surveys across Substation / Feeder / HT-LT workspaces
            </CardDescription>
          </CardHeader>
          <CardContent>
            {!loading && (!data || data.recent_surveys.length === 0) ? (
              <EmptyState
                icon={Route}
                title="No survey runs created yet"
                description="Create a substation, add a feeder (which automatically initializes HT and LT workspaces), and create your first survey run."
                action={
                  <Link href="/substations">
                    <Button size="sm">Manage Substations</Button>
                  </Link>
                }
              />
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="border-b text-[11px] text-muted-foreground uppercase">
                    <tr>
                      <th className="py-2 pr-3 font-semibold">Survey</th>
                      <th className="py-2 pr-3 font-semibold">Hierarchy</th>
                      <th className="py-2 pr-3 font-semibold">Network</th>
                      <th className="py-2 pr-3 font-semibold">Status</th>
                      <th className="py-2 text-right font-semibold">Action</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y">
                    {(data?.recent_surveys || []).map((item) => (
                      <tr key={item.survey_id} className="hover:bg-muted/40">
                        <td className="py-2.5 pr-3">
                          <div className="font-medium text-foreground">{item.survey_name}</div>
                          <div className="font-mono text-[10px] text-muted-foreground">
                            {item.survey_id.slice(0, 8)}…
                          </div>
                        </td>
                        <td className="py-2.5 pr-3 text-muted-foreground">
                          {item.substation_name} / {item.feeder_name}
                        </td>
                        <td className="py-2.5 pr-3">
                          <span className="rounded border bg-secondary px-1.5 py-0.5 text-[10px] font-semibold">
                            {item.network_type}
                          </span>
                        </td>
                        <td className="py-2.5 pr-3">
                          <StatusBadge status={item.latest_job_status || item.status} />
                        </td>
                        <td className="py-2.5 text-right">
                          <Link href={`/surveys/${item.survey_id}`}>
                            <Button size="xs" variant="outline">
                              Open
                            </Button>
                          </Link>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle className="text-base">Workflow Shortcuts</CardTitle>
            <CardDescription className="text-xs">
              Direct access to survey operations
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-2">
            <Link
              href="/substations"
              className="flex items-center justify-between rounded-md border p-2.5 text-xs hover:bg-muted/50"
            >
              <span className="flex items-center gap-2 font-medium">
                <Building2 className="h-4 w-4 text-primary" /> Substations & Feeders
              </span>
              <span className="text-muted-foreground">{data?.counts.substations ?? 0}</span>
            </Link>
            <Link
              href="/feeders"
              className="flex items-center justify-between rounded-md border p-2.5 text-xs hover:bg-muted/50"
            >
              <span className="flex items-center gap-2 font-medium">
                <GitBranch className="h-4 w-4 text-primary" /> HT / LT Feeder Workspaces
              </span>
              <span className="text-muted-foreground">{data?.counts.workspaces ?? 0}</span>
            </Link>
            <Link
              href="/assets"
              className="flex items-center justify-between rounded-md border p-2.5 text-xs hover:bg-muted/50"
            >
              <span className="flex items-center gap-2 font-medium">
                <RadioTower className="h-4 w-4 text-primary" /> Physical Asset Inventory
              </span>
              <span className="text-muted-foreground">{data?.counts.identified_assets ?? 0}</span>
            </Link>
            <Link
              href="/health"
              className="flex items-center justify-between rounded-md border p-2.5 text-xs hover:bg-muted/50"
            >
              <span className="flex items-center gap-2 font-medium">
                <Activity className="h-4 w-4 text-primary" /> System Diagnostics
              </span>
              <StatusBadge status={data?.system.backend_status || "pending"} />
            </Link>
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
