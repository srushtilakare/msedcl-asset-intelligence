"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { GitBranch } from "lucide-react";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { EmptyState } from "@/components/shared/EmptyState";
import { surveyService } from "@/services/survey-service";
import type { Feeder, Substation } from "@/types";

export default function FeedersPage() {
  const [rows, setRows] = useState<Array<{ substation: Substation; feeder: Feeder }>>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    (async () => {
      setLoading(true);
      try {
        const subs = await surveyService.listSubstations();
        const combined: Array<{ substation: Substation; feeder: Feeder }> = [];
        for (const sub of subs) {
          const feeders = await surveyService.listFeeders(sub.id);
          for (const feeder of feeders) {
            combined.push({ substation: sub, feeder });
          }
        }
        setRows(combined);
      } catch (err) {
        setError(err instanceof Error ? err.message : "Failed to load feeders.");
      } finally {
        setLoading(false);
      }
    })();
  }, []);

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold tracking-tight">Feeders & Workspaces</h1>
        <p className="text-xs text-muted-foreground">
          All electrical feeders across substations with separate HT and LT workspaces.
        </p>
      </div>

      {error && (
        <div className="rounded-md border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700">
          {error}
        </div>
      )}

      <Card>
        <CardHeader>
          <CardTitle className="text-base">All Feeders ({rows.length})</CardTitle>
          <CardDescription className="text-xs">
            Select a feeder workspace to view or create HT / LT survey runs
          </CardDescription>
        </CardHeader>
        <CardContent>
          {loading ? (
            <p className="py-8 text-center text-xs text-muted-foreground">Loading feeders...</p>
          ) : rows.length === 0 ? (
            <EmptyState
              icon={GitBranch}
              title="No feeders registered"
              description="Open a substation first to add feeders and generate HT/LT workspaces."
              action={
                <Link href="/substations">
                  <Button size="sm">Go to Substations</Button>
                </Link>
              }
            />
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b text-[11px] text-muted-foreground uppercase">
                  <tr>
                    <th className="py-2 pr-3 font-semibold">Feeder</th>
                    <th className="py-2 pr-3 font-semibold">Code</th>
                    <th className="py-2 pr-3 font-semibold">Substation</th>
                    <th className="py-2 text-right font-semibold">Workspaces</th>
                  </tr>
                </thead>
                <tbody className="divide-y">
                  {rows.map(({ substation, feeder }) => (
                    <tr key={feeder.id} className="hover:bg-muted/40">
                      <td className="py-2.5 pr-3 font-medium">{feeder.name}</td>
                      <td className="py-2.5 pr-3 font-mono text-[11px] text-muted-foreground">
                        {feeder.code || "—"}
                      </td>
                      <td className="py-2.5 pr-3">
                        <Link href={`/substations/${substation.id}`} className="text-primary hover:underline">
                          {substation.name}
                        </Link>
                      </td>
                      <td className="py-2.5 text-right">
                        <div className="inline-flex gap-1.5">
                          <Link href={`/feeders/${feeder.id}?network=HT`}>
                            <Button size="xs" variant="outline">
                              HT Network
                            </Button>
                          </Link>
                          <Link href={`/feeders/${feeder.id}?network=LT`}>
                            <Button size="xs" variant="outline">
                              LT Network
                            </Button>
                          </Link>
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
  );
}
