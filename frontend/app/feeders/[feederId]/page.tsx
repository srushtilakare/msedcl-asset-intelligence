"use client";

import React, { Suspense, useCallback, useEffect, useState } from "react";
import Link from "next/link";
import { useParams, useSearchParams } from "next/navigation";
import { Plus, Route } from "lucide-react";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { StatusBadge } from "@/components/shared/StatusBadge";
import { EmptyState } from "@/components/shared/EmptyState";
import { surveyService } from "@/services/survey-service";
import { useSurveyContext } from "@/components/layout/SurveyContext";
import type { Feeder, NetworkType, Substation, SurveyRun } from "@/types";

function FeederWorkspaceContent() {
  const params = useParams<{ feederId: string }>();
  const searchParams = useSearchParams();
  const feederId = params.feederId;
  const { setContext } = useSurveyContext();

  const initialNet = (searchParams.get("network") === "LT" ? "LT" : "HT") as NetworkType;
  const [networkType, setNetworkType] = useState<NetworkType>(initialNet);
  const [feeder, setFeeder] = useState<Feeder | null>(null);
  const [substation, setSubstation] = useState<Substation | null>(null);
  const [htSurveys, setHtSurveys] = useState<SurveyRun[]>([]);
  const [ltSurveys, setLtSurveys] = useState<SurveyRun[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [surveyName, setSurveyName] = useState("");
  const [creating, setCreating] = useState(false);

  const load = useCallback(async () => {
    try {
      const f = await surveyService.getFeeder(feederId);
      setFeeder(f);
      const sub = await surveyService.getSubstation(f.substation_id);
      setSubstation(sub);

      const htWs = f.workspaces.find((w) => w.network_type === "HT");
      const ltWs = f.workspaces.find((w) => w.network_type === "LT");

      const [htList, ltList] = await Promise.all([
        htWs ? surveyService.listWorkspaceSurveys(htWs.id) : Promise.resolve([]),
        ltWs ? surveyService.listWorkspaceSurveys(ltWs.id) : Promise.resolve([]),
      ]);
      setHtSurveys(htList);
      setLtSurveys(ltList);
      setError(null);

      const activeWs = networkType === "HT" ? htWs : ltWs;
      setContext({
        substationId: sub.id,
        substationName: sub.name,
        feederId: f.id,
        feederName: f.name,
        workspaceId: activeWs?.id,
        networkType,
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load feeder workspaces.");
    } finally {
      setLoading(false);
    }
  }, [feederId, networkType, setContext]);

  useEffect(() => {
    void Promise.resolve().then(() => load());
  }, [load]);

  const activeWorkspace = feeder?.workspaces.find((w) => w.network_type === networkType);
  const activeSurveys = networkType === "HT" ? htSurveys : ltSurveys;

  const handleCreateSurvey = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!activeWorkspace) return;
    if (!surveyName.trim()) {
      setError("Survey run name is required.");
      return;
    }
    setCreating(true);
    setError(null);
    try {
      await surveyService.createSurveyRun(activeWorkspace.id, { name: surveyName.trim() });
      setSurveyName("");
      await load();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to create survey run.");
    } finally {
      setCreating(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-bold tracking-tight">
            {feeder ? feeder.name : "Feeder Workspaces"}
          </h1>
          <p className="text-xs text-muted-foreground">
            Substation: {substation?.name || "—"} · Isolated HT and LT survey workspaces.
          </p>
        </div>

        {/* HT / LT Segmented Switch */}
        <div
          role="tablist"
          aria-label="Network workspace switcher"
          className="inline-flex rounded-lg border bg-card p-1"
        >
          {(["HT", "LT"] as const).map((net) => (
            <button
              key={net}
              role="tab"
              aria-selected={networkType === net}
              type="button"
              onClick={() => setNetworkType(net)}
              className={`rounded-md px-4 py-1.5 text-xs font-semibold transition-colors ${
                networkType === net
                  ? "bg-primary text-primary-foreground"
                  : "text-muted-foreground hover:text-foreground"
              }`}
            >
              {net} Network ({net === "HT" ? htSurveys.length : ltSurveys.length})
            </button>
          ))}
        </div>
      </div>

      {error && (
        <div className="rounded-md border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700">
          {error}
        </div>
      )}

      <div className="grid gap-4 lg:grid-cols-3">
        <Card>
          <CardHeader>
            <CardTitle className="text-base">New {networkType} Survey Run</CardTitle>
            <CardDescription className="text-xs">
              Creates a survey run inside the isolated {networkType} workspace
            </CardDescription>
          </CardHeader>
          <CardContent>
            <form onSubmit={handleCreateSurvey} className="space-y-3">
              <div>
                <label className="mb-1 block text-xs font-medium" htmlFor="survey-run-name">
                  Survey Run Name *
                </label>
                <input
                  id="survey-run-name"
                  type="text"
                  required
                  value={surveyName}
                  onChange={(e) => setSurveyName(e.target.value)}
                  placeholder={`e.g., ${networkType} Survey Run 01`}
                  className="w-full rounded-md border bg-background px-3 py-1.5 text-xs focus:ring-2 focus:ring-ring focus:outline-none"
                />
              </div>
              <Button type="submit" size="sm" className="w-full" disabled={creating || !activeWorkspace}>
                <Plus className="mr-1.5 h-3.5 w-3.5" />
                {creating ? "Creating..." : `Create ${networkType} Survey`}
              </Button>
            </form>
          </CardContent>
        </Card>

        <Card className="lg:col-span-2">
          <CardHeader>
            <CardTitle className="text-base">
              {networkType} Workspace Survey Runs ({activeSurveys.length})
            </CardTitle>
            <CardDescription className="text-xs">
              HT and LT survey runs, artifacts, and asset inventories remain strictly isolated.
            </CardDescription>
          </CardHeader>
          <CardContent>
            {loading ? (
              <p className="py-8 text-center text-xs text-muted-foreground">Loading survey runs...</p>
            ) : activeSurveys.length === 0 ? (
              <EmptyState
                icon={Route}
                title={`No ${networkType} survey runs yet`}
                description={`Create a new ${networkType} survey run to register a drone video folder and start processing.`}
              />
            ) : (
              <div className="space-y-2.5">
                {activeSurveys.map((run) => (
                  <div
                    key={run.id}
                    className="flex flex-wrap items-center justify-between gap-3 rounded-lg border p-3 hover:bg-muted/30"
                  >
                    <div className="min-w-0">
                      <div className="flex items-center gap-2">
                        <span className="text-sm font-semibold">{run.name}</span>
                        <StatusBadge status={run.status} />
                      </div>
                      <div className="mt-0.5 truncate text-[11px] text-muted-foreground">
                        Folder: {run.source_folder || "Not registered"} · Created:{" "}
                        {new Date(run.created_at).toLocaleString()}
                      </div>
                    </div>
                    <Link
                      href={`/surveys/${run.id}`}
                      onClick={() =>
                        feeder &&
                        substation &&
                        activeWorkspace &&
                        setContext({
                          substationId: substation.id,
                          substationName: substation.name,
                          feederId: feeder.id,
                          feederName: feeder.name,
                          workspaceId: activeWorkspace.id,
                          networkType,
                          surveyId: run.id,
                          surveyName: run.name,
                        })
                      }
                    >
                      <Button size="xs">Open Workspace</Button>
                    </Link>
                  </div>
                ))}
              </div>
            )}
          </CardContent>
        </Card>
      </div>
    </div>
  );
}

export default function FeederWorkspacePage() {
  return (
    <Suspense fallback={<p className="py-8 text-center text-xs text-muted-foreground">Loading feeder workspaces...</p>}>
      <FeederWorkspaceContent />
    </Suspense>
  );
}
