"use client";

import React, { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import { Building2, Edit3, Plus, Search } from "lucide-react";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { EmptyState } from "@/components/shared/EmptyState";
import { surveyService } from "@/services/survey-service";
import { useSurveyContext } from "@/components/layout/SurveyContext";
import type { Substation } from "@/types";

export default function SubstationsPage() {
  const { setContext } = useSurveyContext();
  const [items, setItems] = useState<Substation[]>([]);
  const [feederCounts, setFeederCounts] = useState<Record<string, number>>({});
  const [search, setSearch] = useState("");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [name, setName] = useState("");
  const [code, setCode] = useState("");
  const [creating, setCreating] = useState(false);

  const [editingId, setEditingId] = useState<string | null>(null);
  const [editName, setEditName] = useState("");
  const [editCode, setEditCode] = useState("");

  const load = useCallback(async () => {
    try {
      const list = await surveyService.listSubstations();
      const counts: Record<string, number> = {};
      await Promise.all(
        list.map(async (sub) => {
          try {
            const feeders = await surveyService.listFeeders(sub.id);
            counts[sub.id] = feeders.length;
          } catch {
            counts[sub.id] = 0;
          }
        })
      );
      setItems(list);
      setFeederCounts(counts);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load substations.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    const t = Promise.resolve().then(() => load());
    void t;
  }, [load]);

  const handleCreate = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!name.trim()) {
      setError("Substation name is required.");
      return;
    }
    setCreating(true);
    setError(null);
    try {
      await surveyService.createSubstation({
        name: name.trim(),
        code: code.trim() || undefined,
      });
      setName("");
      setCode("");
      await load();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to create substation.");
    } finally {
      setCreating(false);
    }
  };

  const handleSaveEdit = async (id: string) => {
    if (!editName.trim()) {
      setError("Substation name cannot be empty.");
      return;
    }
    setError(null);
    try {
      await surveyService.updateSubstation(id, {
        name: editName.trim(),
        code: editCode.trim() || undefined,
      });
      setEditingId(null);
      await load();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to update substation.");
    }
  };

  const filtered = items.filter((s) => {
    const q = search.trim().toLowerCase();
    if (!q) return true;
    return (
      s.name.toLowerCase().includes(q) ||
      (s.code || "").toLowerCase().includes(q)
    );
  });

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-bold tracking-tight">Substations</h1>
          <p className="text-xs text-muted-foreground">
            Manage MSEDCL electrical substations. Select a substation to manage its feeders and HT/LT workspaces.
          </p>
        </div>
      </div>

      {error && (
        <div className="rounded-md border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700 dark:border-red-900 dark:bg-red-950/40 dark:text-red-300">
          {error}
        </div>
      )}

      <div className="grid gap-4 lg:grid-cols-3">
        <Card>
          <CardHeader>
            <CardTitle className="text-base">Add Substation</CardTitle>
            <CardDescription className="text-xs">
              Register a new substation in the survey database
            </CardDescription>
          </CardHeader>
          <CardContent>
            <form onSubmit={handleCreate} className="space-y-3">
              <div>
                <label className="mb-1 block text-xs font-medium" htmlFor="sub-name">
                  Substation Name *
                </label>
                <input
                  id="sub-name"
                  type="text"
                  required
                  value={name}
                  onChange={(e) => setName(e.target.value)}
                  placeholder="e.g., Rahuri 33/11kV Substation"
                  className="w-full rounded-md border bg-background px-3 py-1.5 text-xs focus:ring-2 focus:ring-ring focus:outline-none"
                />
              </div>
              <div>
                <label className="mb-1 block text-xs font-medium" htmlFor="sub-code">
                  Substation Code
                </label>
                <input
                  id="sub-code"
                  type="text"
                  value={code}
                  onChange={(e) => setCode(e.target.value)}
                  placeholder="e.g., SUB-RHR-01"
                  className="w-full rounded-md border bg-background px-3 py-1.5 text-xs focus:ring-2 focus:ring-ring focus:outline-none"
                />
              </div>
              <Button type="submit" size="sm" className="w-full" disabled={creating}>
                <Plus className="mr-1.5 h-3.5 w-3.5" />
                {creating ? "Creating..." : "Create Substation"}
              </Button>
            </form>
          </CardContent>
        </Card>

        <Card className="lg:col-span-2">
          <CardHeader className="flex flex-row items-center justify-between gap-3">
            <div>
              <CardTitle className="text-base">Registered Substations ({filtered.length})</CardTitle>
              <CardDescription className="text-xs">
                Click a substation to view and manage its feeders
              </CardDescription>
            </div>
            <div className="relative w-56">
              <Search className="absolute top-2 left-2.5 h-3.5 w-3.5 text-muted-foreground" />
              <input
                type="text"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="Search name or code..."
                className="w-full rounded-md border bg-background py-1.5 pr-3 pl-8 text-xs focus:ring-2 focus:ring-ring focus:outline-none"
              />
            </div>
          </CardHeader>
          <CardContent>
            {loading ? (
              <p className="py-8 text-center text-xs text-muted-foreground">Loading substations...</p>
            ) : filtered.length === 0 ? (
              <EmptyState
                icon={Building2}
                title="No matching substations"
                description="Add a substation using the form on the left to start organizing feeders and drone surveys."
              />
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="border-b text-[11px] text-muted-foreground uppercase">
                    <tr>
                      <th className="py-2 pr-3 font-semibold">Name</th>
                      <th className="py-2 pr-3 font-semibold">Code</th>
                      <th className="py-2 pr-3 font-semibold">Feeders</th>
                      <th className="py-2 pr-3 font-semibold">Created</th>
                      <th className="py-2 text-right font-semibold">Actions</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y">
                    {filtered.map((sub) => (
                      <tr key={sub.id} className="hover:bg-muted/40">
                        <td className="py-2.5 pr-3 font-medium">
                          {editingId === sub.id ? (
                            <input
                              type="text"
                              value={editName}
                              onChange={(e) => setEditName(e.target.value)}
                              className="w-full rounded border bg-background px-2 py-1 text-xs"
                            />
                          ) : (
                            <Link
                              href={`/substations/${sub.id}`}
                              onClick={() =>
                                setContext({ substationId: sub.id, substationName: sub.name })
                              }
                              className="text-primary hover:underline"
                            >
                              {sub.name}
                            </Link>
                          )}
                        </td>
                        <td className="py-2.5 pr-3 font-mono text-[11px] text-muted-foreground">
                          {editingId === sub.id ? (
                            <input
                              type="text"
                              value={editCode}
                              onChange={(e) => setEditCode(e.target.value)}
                              className="w-28 rounded border bg-background px-2 py-1 text-xs"
                            />
                          ) : (
                            sub.code || "—"
                          )}
                        </td>
                        <td className="py-2.5 pr-3 tabular-nums">{feederCounts[sub.id] ?? 0}</td>
                        <td className="py-2.5 pr-3 text-muted-foreground">
                          {new Date(sub.created_at).toLocaleDateString()}
                        </td>
                        <td className="py-2.5 text-right">
                          <div className="inline-flex items-center gap-1.5">
                            {editingId === sub.id ? (
                              <>
                                <Button size="xs" onClick={() => void handleSaveEdit(sub.id)}>
                                  Save
                                </Button>
                                <Button
                                  size="xs"
                                  variant="ghost"
                                  onClick={() => setEditingId(null)}
                                >
                                  Cancel
                                </Button>
                              </>
                            ) : (
                              <>
                                <Button
                                  size="xs"
                                  variant="ghost"
                                  onClick={() => {
                                    setEditingId(sub.id);
                                    setEditName(sub.name);
                                    setEditCode(sub.code || "");
                                  }}
                                  title="Edit substation"
                                >
                                  <Edit3 className="h-3.5 w-3.5" />
                                </Button>
                                <Link
                                  href={`/substations/${sub.id}`}
                                  onClick={() =>
                                    setContext({ substationId: sub.id, substationName: sub.name })
                                  }
                                >
                                  <Button size="xs" variant="outline">
                                    Open
                                  </Button>
                                </Link>
                              </>
                            )}
                          </div>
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
