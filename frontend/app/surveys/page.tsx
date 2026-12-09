"use client";

import React, { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import { Plus, Route, Search } from "lucide-react";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { StatusBadge } from "@/components/shared/StatusBadge";
import { EmptyState } from "@/components/shared/EmptyState";
import { surveyService } from "@/services/survey-service";
import { useSurveyContext } from "@/components/layout/SurveyContext";
import type { Feeder, ImageProcessingMode, InputType, NetworkType, Substation, SurveyListItem } from "@/types";

export default function SurveysPage() {
  const { setContext } = useSurveyContext();
  const [surveys, setSurveys] = useState<SurveyListItem[]>([]);
  const [substations, setSubstations] = useState<Substation[]>([]);
  const [feeders, setFeeders] = useState<Feeder[]>([]);
  const [selectedSub, setSelectedSub] = useState("");
  const [selectedFeeder, setSelectedFeeder] = useState("");
  const [selectedNet, setSelectedNet] = useState<NetworkType>("HT");
  const [inputType, setInputType] = useState<InputType>("video_srt");
  const [imageMode, setImageMode] = useState<ImageProcessingMode>("individual_pole_images");
  const [recursiveScan, setRecursiveScan] = useState(true);
  const [newName, setNewName] = useState("");
  const [search, setSearch] = useState("");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    try {
      const [sList, subList] = await Promise.all([
        surveyService.listAllSurveys(),
        surveyService.listSubstations(),
      ]);
      setSurveys(sList);
      setSubstations(subList);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load survey runs.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void Promise.resolve().then(() => load());
  }, [load]);

  useEffect(() => {
    if (!selectedSub) {
      void Promise.resolve().then(() => {
        setFeeders([]);
        setSelectedFeeder("");
      });
      return;
    }
    surveyService
      .listFeeders(selectedSub)
      .then((list) => {
        setFeeders(list);
        setSelectedFeeder(list[0]?.id || "");
      })
      .catch(() => setFeeders([]));
  }, [selectedSub]);

  const handleCreate = async (e: React.FormEvent) => {
    e.preventDefault();
    const feeder = feeders.find((f) => f.id === selectedFeeder);
    const ws = feeder?.workspaces.find((w) => w.network_type === selectedNet);
    if (!ws) {
      setError("Select a substation and feeder with an active workspace first.");
      return;
    }
    if (!newName.trim()) {
      setError("Survey name is required.");
      return;
    }
    setError(null);
    try {
      await surveyService.createSurveyRun(ws.id, {
        name: newName.trim(),
        input_type: inputType,
        image_processing_mode: inputType === "geotagged_images" ? imageMode : null,
        recursive_scan: recursiveScan,
      });
      setNewName("");
      await load();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to create survey run.");
    }
  };

  const filtered = surveys.filter((s) => {
    const q = search.trim().toLowerCase();
    if (!q) return true;
    return (
      s.name.toLowerCase().includes(q) ||
      s.substation_name.toLowerCase().includes(q) ||
      s.feeder_name.toLowerCase().includes(q) ||
      s.network_type.toLowerCase().includes(q)
    );
  });

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold tracking-tight">Survey Runs</h1>
        <p className="text-xs text-muted-foreground">
          Create and open drone survey runs across Substation / Feeder / HT-LT workspaces.
        </p>
      </div>

      {error && (
        <div className="rounded-md border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700">
          {error}
        </div>
      )}

      <div className="grid gap-4 lg:grid-cols-4">
        <Card>
          <CardHeader>
            <CardTitle className="text-base">Create Survey Run</CardTitle>
            <CardDescription className="text-xs">
              Select Substation, Feeder, and HT/LT Workspace
            </CardDescription>
          </CardHeader>
          <CardContent>
            <form onSubmit={handleCreate} className="space-y-3">
              <div>
                <label className="mb-1 block text-xs font-medium">Substation</label>
                <select
                  value={selectedSub}
                  onChange={(e) => setSelectedSub(e.target.value)}
                  className="w-full rounded-md border bg-background px-2.5 py-1.5 text-xs"
                >
                  <option value="">Select substation...</option>
                  {substations.map((s) => (
                    <option key={s.id} value={s.id}>
                      {s.name}
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label className="mb-1 block text-xs font-medium">Feeder</label>
                <select
                  value={selectedFeeder}
                  onChange={(e) => setSelectedFeeder(e.target.value)}
                  disabled={!selectedSub}
                  className="w-full rounded-md border bg-background px-2.5 py-1.5 text-xs"
                >
                  <option value="">Select feeder...</option>
                  {feeders.map((f) => (
                    <option key={f.id} value={f.id}>
                      {f.name}
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label className="mb-1 block text-xs font-medium">Network Type</label>
                <div className="grid grid-cols-2 gap-1.5">
                  {(["HT", "LT"] as const).map((net) => (
                    <button
                      key={net}
                      type="button"
                      onClick={() => setSelectedNet(net)}
                      className={`rounded-md border py-1.5 text-xs font-semibold ${
                        selectedNet === net
                          ? "border-primary bg-primary text-primary-foreground"
                          : "bg-background text-muted-foreground"
                      }`}
                    >
                      {net}
                    </button>
                  ))}
                </div>
              </div>
              <div>
                <label className="mb-1 block text-xs font-medium">Input Source Workflow</label>
                <div className="grid grid-cols-2 gap-1.5">
                  <button
                    type="button"
                    onClick={() => setInputType("video_srt")}
                    className={`rounded-md border py-1.5 text-[11px] font-semibold ${
                      inputType === "video_srt"
                        ? "border-primary bg-primary text-primary-foreground"
                        : "bg-background text-muted-foreground"
                    }`}
                  >
                    Video + SRT
                  </button>
                  <button
                    type="button"
                    onClick={() => setInputType("geotagged_images")}
                    className={`rounded-md border py-1.5 text-[11px] font-semibold ${
                      inputType === "geotagged_images"
                        ? "border-primary bg-primary text-primary-foreground"
                        : "bg-background text-muted-foreground"
                    }`}
                  >
                    Geotagged Images
                  </button>
                </div>
              </div>
              {inputType === "geotagged_images" && (
                <div className="space-y-2 rounded-md border bg-muted/20 p-2 text-[11px]">
                  <div>
                    <label className="mb-1 block font-medium">Image Mode</label>
                    <select
                      value={imageMode}
                      onChange={(e) => setImageMode(e.target.value as ImageProcessingMode)}
                      className="w-full rounded border bg-background px-2 py-1 text-xs"
                    >
                      <option value="individual_pole_images">Individual Pole Images (Default)</option>
                      <option value="original_scene_images">Original Scene Images (Detect Poles)</option>
                      <option value="multi_view_dji_images">DJI Multi-View Pole Images</option>
                    </select>
                  </div>
                  <label className="inline-flex items-center gap-1.5">
                    <input
                      type="checkbox"
                      checked={recursiveScan}
                      onChange={(e) => setRecursiveScan(e.target.checked)}
                    />
                    Recursive Subfolder Scan
                  </label>
                </div>
              )}
              <div>
                <label className="mb-1 block text-xs font-medium">Survey Name *</label>
                <input
                  type="text"
                  required
                  value={newName}
                  onChange={(e) => setNewName(e.target.value)}
                  placeholder="e.g., HT Survey Oct 2026"
                  className="w-full rounded-md border bg-background px-2.5 py-1.5 text-xs"
                />
              </div>
              <Button type="submit" size="sm" className="w-full" disabled={!selectedFeeder}>
                <Plus className="mr-1.5 h-3.5 w-3.5" /> Create Survey Run
              </Button>
            </form>
          </CardContent>
        </Card>

        <Card className="lg:col-span-3">
          <CardHeader className="flex flex-row items-center justify-between gap-3">
            <div>
              <CardTitle className="text-base">All Survey Runs ({filtered.length})</CardTitle>
              <CardDescription className="text-xs">
                Open a survey to register drone folders, monitor processing, and inspect assets
              </CardDescription>
            </div>
            <div className="relative w-56">
              <Search className="absolute top-2 left-2.5 h-3.5 w-3.5 text-muted-foreground" />
              <input
                type="text"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="Search surveys..."
                className="w-full rounded-md border bg-background py-1.5 pr-3 pl-8 text-xs"
              />
            </div>
          </CardHeader>
          <CardContent>
            {loading ? (
              <p className="py-8 text-center text-xs text-muted-foreground">Loading surveys...</p>
            ) : filtered.length === 0 ? (
              <EmptyState
                icon={Route}
                title="No survey runs found"
                description="Create a survey run on the left or navigate via Substations -> Feeders."
              />
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="border-b text-[11px] text-muted-foreground uppercase">
                    <tr>
                      <th className="py-2 pr-3 font-semibold">Survey Run</th>
                      <th className="py-2 pr-3 font-semibold">Substation / Feeder</th>
                      <th className="py-2 pr-3 font-semibold">Network</th>
                      <th className="py-2 pr-3 font-semibold">Status</th>
                      <th className="py-2 pr-3 font-semibold">Assets</th>
                      <th className="py-2 text-right font-semibold">Action</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y">
                    {filtered.map((s) => (
                      <tr key={s.id} className="hover:bg-muted/40">
                        <td className="py-2.5 pr-3">
                          <div className="font-medium">{s.name}</div>
                          <div className="max-w-xs truncate font-mono text-[10px] text-muted-foreground">
                            {s.source_folder || "No input folder registered"}
                          </div>
                        </td>
                        <td className="py-2.5 pr-3 text-muted-foreground">
                          {s.substation_name} / {s.feeder_name}
                        </td>
                        <td className="py-2.5 pr-3">
                          <span className="rounded border bg-secondary px-1.5 py-0.5 text-[10px] font-semibold">
                            {s.network_type}
                          </span>
                        </td>
                        <td className="py-2.5 pr-3">
                          <StatusBadge status={s.latest_job?.status || s.status} />
                        </td>
                        <td className="py-2.5 pr-3 tabular-nums">{s.asset_count}</td>
                        <td className="py-2.5 text-right">
                          <Link
                            href={`/surveys/${s.id}`}
                            onClick={() =>
                              setContext({
                                substationId: s.substation_id,
                                substationName: s.substation_name,
                                feederId: s.feeder_id,
                                feederName: s.feeder_name,
                                workspaceId: s.workspace_id,
                                networkType: s.network_type,
                                surveyId: s.id,
                                surveyName: s.name,
                              })
                            }
                          >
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
      </div>
    </div>
  );
}
