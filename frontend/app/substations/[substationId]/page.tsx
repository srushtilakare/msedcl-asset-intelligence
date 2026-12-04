"use client";

import React, { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import { useParams } from "next/navigation";
import { GitBranch, Plus } from "lucide-react";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { EmptyState } from "@/components/shared/EmptyState";
import { surveyService } from "@/services/survey-service";
import { useSurveyContext } from "@/components/layout/SurveyContext";
import type { Feeder, Substation } from "@/types";

export default function SubstationDetailPage() {
  const params = useParams<{ substationId: string }>();
  const substationId = params.substationId;
  const { setContext } = useSurveyContext();

  const [substation, setSubstation] = useState<Substation | null>(null);
  const [feeders, setFeeders] = useState<Feeder[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [name, setName] = useState("");
  const [code, setCode] = useState("");
  const [creating, setCreating] = useState(false);

  const load = useCallback(async () => {
    try {
      const [sub, fList] = await Promise.all([
        surveyService.getSubstation(substationId),
        surveyService.listFeeders(substationId),
      ]);
      setSubstation(sub);
      setFeeders(fList);
      setError(null);
      setContext({ substationId: sub.id, substationName: sub.name });
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load substation details.");
    } finally {
      setLoading(false);
    }
  }, [substationId, setContext]);

  useEffect(() => {
    void Promise.resolve().then(() => load());
  }, [load]);

  const handleCreateFeeder = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!name.trim()) {
      setError("Feeder name is required.");
      return;
    }
    setCreating(true);
    setError(null);
    try {
      await surveyService.createFeeder(substationId, {
        name: name.trim(),
        code: code.trim() || undefined,
      });
      setName("");
      setCode("");
      await load();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to create feeder.");
    } finally {
      setCreating(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-bold tracking-tight">
            {substation ? substation.name : "Substation Details"}
          </h1>
          <p className="text-xs text-muted-foreground">
            Code: {substation?.code || "—"} · Feeders automatically create isolated HT and LT workspaces.
          </p>
        </div>
        <Link href="/substations">
          <Button size="sm" variant="outline">
            All Substations
          </Button>
        </Link>
      </div>

      {error && (
        <div className="rounded-md border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700 dark:border-red-900 dark:bg-red-950/40 dark:text-red-300">
          {error}
        </div>
      )}

      <div className="grid gap-4 lg:grid-cols-3">
        <Card>
          <CardHeader>
            <CardTitle className="text-base">Add Feeder</CardTitle>
            <CardDescription className="text-xs">
              Creates a feeder with separate HT and LT workspaces
            </CardDescription>
          </CardHeader>
          <CardContent>
            <form onSubmit={handleCreateFeeder} className="space-y-3">
              <div>
                <label className="mb-1 block text-xs font-medium" htmlFor="feeder-name">
                  Feeder Name *
                </label>
                <input
                  id="feeder-name"
                  type="text"
                  required
                  value={name}
                  onChange={(e) => setName(e.target.value)}
                  placeholder="e.g., Feeder 01 Rural"
                  className="w-full rounded-md border bg-background px-3 py-1.5 text-xs focus:ring-2 focus:ring-ring focus:outline-none"
                />
              </div>
              <div>
                <label className="mb-1 block text-xs font-medium" htmlFor="feeder-code">
                  Feeder Code
                </label>
                <input
                  id="feeder-code"
                  type="text"
                  value={code}
                  onChange={(e) => setCode(e.target.value)}
                  placeholder="e.g., FDR-01"
                  className="w-full rounded-md border bg-background px-3 py-1.5 text-xs focus:ring-2 focus:ring-ring focus:outline-none"
                />
              </div>
              <Button type="submit" size="sm" className="w-full" disabled={creating}>
                <Plus className="mr-1.5 h-3.5 w-3.5" />
                {creating ? "Creating..." : "Create Feeder"}
              </Button>
            </form>
          </CardContent>
        </Card>

        <Card className="lg:col-span-2">
          <CardHeader>
            <CardTitle className="text-base">Feeders ({feeders.length})</CardTitle>
            <CardDescription className="text-xs">
              Open a feeder to switch between its HT Network and LT Network workspaces
            </CardDescription>
          </CardHeader>
          <CardContent>
            {loading ? (
              <p className="py-8 text-center text-xs text-muted-foreground">Loading feeders...</p>
            ) : feeders.length === 0 ? (
              <EmptyState
                icon={GitBranch}
                title="No feeders in this substation"
                description="Create a feeder on the left to initialize its HT and LT survey workspaces."
              />
            ) : (
              <div className="space-y-2.5">
                {feeders.map((f) => (
                  <div
                    key={f.id}
                    className="flex flex-wrap items-center justify-between gap-3 rounded-lg border p-3 hover:bg-muted/30"
                  >
                    <div>
                      <div className="text-sm font-semibold">{f.name}</div>
                      <div className="text-[11px] text-muted-foreground">
                        Code: {f.code || "—"} · Workspaces:{" "}
                        {f.workspaces.map((w) => w.network_type).join(", ")}
                      </div>
                    </div>
                    <div className="flex items-center gap-2">
                      {f.workspaces.map((ws) => (
                        <Link
                          key={ws.id}
                          href={`/feeders/${f.id}?network=${ws.network_type}`}
                          onClick={() =>
                            substation &&
                            setContext({
                              substationId: substation.id,
                              substationName: substation.name,
                              feederId: f.id,
                              feederName: f.name,
                              workspaceId: ws.id,
                              networkType: ws.network_type,
                            })
                          }
                        >
                          <Button size="xs" variant="outline">
                            {ws.network_type} Workspace
                          </Button>
                        </Link>
                      ))}
                    </div>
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
