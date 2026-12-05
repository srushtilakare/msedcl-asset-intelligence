"use client";

import React, { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import { ShieldCheck } from "lucide-react";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { StatusBadge } from "@/components/shared/StatusBadge";
import { EmptyState } from "@/components/shared/EmptyState";
import { assetService } from "@/services/asset-service";
import type { PhysicalAssetDetail, PhysicalAssetSummary } from "@/types";

export function ClassificationReviewPanel({ surveyId }: { surveyId: string }) {
  const [assets, setAssets] = useState<PhysicalAssetSummary[]>([]);
  const [filter, setFilter] = useState("all");
  const [selectedId, setSelectedId] = useState("");
  const [detail, setDetail] = useState<PhysicalAssetDetail | null>(null);
  const [reviewer, setReviewer] = useState("engineer");
  const [correctedClass, setCorrectedClass] = useState("11kv_pole");
  const [correctedMaterial, setCorrectedMaterial] = useState("");
  const [selectedFrameOverride, setSelectedFrameOverride] = useState<string>("");
  const [notes, setNotes] = useState("");
  const [msg, setMsg] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);

  const loadList = useCallback(async () => {
    const list = await assetService.listSurveyAssets(surveyId);
    setAssets(list);
    if (list.length > 0 && !selectedId) {
      setSelectedId((list.find((a) => a.review_required) || list[0]).id);
    }
  }, [surveyId, selectedId]);

  useEffect(() => {
    void Promise.resolve().then(() => loadList());
  }, [loadList]);

  useEffect(() => {
    if (!selectedId) {
      void Promise.resolve().then(() => setDetail(null));
      return;
    }
    assetService
      .getAssetDetails(selectedId)
      .then((d) => {
        setDetail(d);
        if (d.predicted_class) setCorrectedClass(d.predicted_class);
        setCorrectedMaterial(d.pole_material ? d.pole_material.toUpperCase() : "");
        setSelectedFrameOverride("");
      })
      .catch(() => setDetail(null));
  }, [selectedId]);

  const filtered = assets.filter((a) => {
    if (filter === "review") return a.review_required;
    if (filter === "low_conf") return (a.classification_confidence ?? 0) < 0.6;
    if (["11kv_pole", "33kv_pole", "dtc", "lt_pole", "ht_lt_composite"].includes(filter)) {
      return a.predicted_class === filter;
    }
    return true;
  });

  const submit = async (
    decision: "approved" | "corrected" | "flagged_duplicate" | "unresolved" | "rejected"
  ) => {
    if (!selectedId) return;
    setErr(null);
    setMsg(null);
    try {
      await assetService.submitReview(selectedId, {
        reviewer: reviewer.trim() || "engineer",
        decision,
        reviewed_class: decision === "corrected" ? correctedClass : undefined,
        reviewed_material:
          decision === "corrected" && correctedMaterial ? correctedMaterial : undefined,
        reviewed_classification_view_frame:
          decision === "corrected" && selectedFrameOverride
            ? Number(selectedFrameOverride)
            : undefined,
        notes: notes.trim() || undefined,
      });
      setMsg(
        `Review decision '${decision}' saved. Original automatic prediction stays preserved in audit history.`
      );
      await loadList();
      const d = await assetService.getAssetDetails(selectedId);
      setDetail(d);
    } catch (e) {
      setErr(e instanceof Error ? e.message : "Failed to save review.");
    }
  };

  if (assets.length === 0) {
    return (
      <EmptyState
        icon={ShieldCheck}
        title="No classification predictions yet"
        description="Classification review becomes available after running Complete Automation with a configured hierarchical ConvNeXt classifier."
      />
    );
  }

  const latestCls = detail?.classification_results?.[0];

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center gap-1.5">
        {[
          { key: "all", label: "All" },
          { key: "11kv_pole", label: "11kV" },
          { key: "33kv_pole", label: "33kV" },
          { key: "dtc", label: "DTC" },
          { key: "lt_pole", label: "LT" },
          { key: "ht_lt_composite", label: "HT-LT Composite" },
          { key: "low_conf", label: "Low Confidence" },
          { key: "review", label: "Requires Review" },
        ].map((f) => (
          <Button
            key={f.key}
            size="xs"
            variant={filter === f.key ? "default" : "outline"}
            onClick={() => setFilter(f.key)}
          >
            {f.label}
          </Button>
        ))}
      </div>

      <div className="grid gap-4 lg:grid-cols-3">
        <Card>
          <CardHeader>
            <CardTitle className="text-sm">Assets ({filtered.length})</CardTitle>
          </CardHeader>
          <CardContent className="max-h-[480px] space-y-1.5 overflow-y-auto">
            {filtered.map((a) => (
              <button
                key={a.id}
                type="button"
                onClick={() => setSelectedId(a.id)}
                className={`flex w-full items-center justify-between rounded-md border p-2 text-left text-xs ${
                  a.id === selectedId ? "border-primary bg-primary/5" : "hover:bg-muted/40"
                }`}
              >
                <div>
                  <div className="font-mono font-semibold">{a.asset_code}</div>
                  <div className="text-[11px] text-muted-foreground">
                    {a.predicted_class || "—"} ({a.classification_confidence?.toFixed(2) ?? "—"})
                  </div>
                </div>
                <StatusBadge status={a.review_required ? "requires_review" : "confident"} />
              </button>
            ))}
          </CardContent>
        </Card>

        {detail && (
          <Card className="lg:col-span-2">
            <CardHeader className="flex flex-row items-center justify-between">
              <div>
                <CardTitle className="text-base">{detail.asset_code} — Classification Review</CardTitle>
                <CardDescription className="text-xs">
                  Model: {latestCls?.model_name || "—"} ({detail.classification_model_version || "—"})
                </CardDescription>
              </div>
              <Link href={`/assets/${detail.id}`}>
                <Button size="xs" variant="outline">
                  Full Asset Details
                </Button>
              </Link>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="grid gap-4 md:grid-cols-2">
                <div>
                  <div className="mb-1 text-xs font-semibold">Selected Classification View</div>
                  <img
                    src={assetService.getAssetImageUrl(detail.id, "classification_view")}
                    alt={detail.asset_code}
                    className="aspect-square w-full rounded-md border bg-muted object-contain"
                  />
                </div>
                <div className="space-y-3 text-xs">
                  <div>
                    <div className="text-muted-foreground">Current Asset Class / Material</div>
                    <div className="font-mono text-lg font-bold">
                      {detail.predicted_class || "—"}
                      {detail.pole_material ? ` · ${detail.pole_material.toUpperCase()}` : ""}
                    </div>
                    {detail.internal_asset_id && (
                      <div className="font-mono text-[10px] text-muted-foreground">
                        Internal ID: {detail.internal_asset_id}
                      </div>
                    )}
                    {detail.review_reason && (
                      <div className="mt-1 rounded border border-amber-200 bg-amber-50 p-1.5 text-[11px] text-amber-900">
                        {detail.review_reason}
                      </div>
                    )}
                  </div>
                  {latestCls && (
                    <div className="space-y-1.5">
                      <div className="font-semibold">Original Model Probabilities</div>
                      {Object.entries(latestCls.probabilities).map(([cls, prob]) => (
                        <div key={cls} className="space-y-0.5">
                          <div className="flex justify-between font-mono text-[11px]">
                            <span>{cls}</span>
                            <span>{(prob * 100).toFixed(1)}%</span>
                          </div>
                          <div className="h-1.5 overflow-hidden rounded-full bg-muted">
                            <div
                              className="h-full bg-primary"
                              style={{ width: `${Math.min(100, prob * 100)}%` }}
                            />
                          </div>
                        </div>
                      ))}
                      {latestCls.contextual_mismatch && (
                        <div className="rounded border border-amber-300 bg-amber-50 p-2 text-[11px] text-amber-900">
                          HT/LT Contextual Mismatch Warning: {latestCls.review_reason}
                        </div>
                      )}
                    </div>
                  )}
                </div>
              </div>

              {/* Review Action Form */}
              <div className="space-y-2 border-t pt-3 text-xs">
                <div className="font-semibold">Record Authorized Review Decision</div>
                {err && <div className="text-red-600">{err}</div>}
                {msg && <div className="text-emerald-700">{msg}</div>}
                <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-4">
                  <input
                    type="text"
                    value={reviewer}
                    onChange={(e) => setReviewer(e.target.value)}
                    placeholder="Reviewer identity"
                    className="rounded border bg-background px-2.5 py-1.5"
                  />
                  <select
                    value={correctedClass}
                    onChange={(e) => setCorrectedClass(e.target.value)}
                    className="rounded border bg-background px-2.5 py-1.5 font-mono"
                  >
                    <option value="11kv_pole">11kv_pole</option>
                    <option value="33kv_pole">33kv_pole</option>
                    <option value="dtc">dtc</option>
                    <option value="lt_pole">lt_pole</option>
                    <option value="ht_lt_composite">ht_lt_composite (manual)</option>
                  </select>
                  <select
                    value={correctedMaterial}
                    onChange={(e) => setCorrectedMaterial(e.target.value)}
                    className="rounded border bg-background px-2.5 py-1.5 font-mono"
                  >
                    <option value="">Material: Keep Current</option>
                    <option value="PSC">Material: PSC</option>
                    <option value="RSJ">Material: RSJ</option>
                  </select>
                  <input
                    type="text"
                    value={notes}
                    onChange={(e) => setNotes(e.target.value)}
                    placeholder="Review notes..."
                    className="rounded border bg-background px-2.5 py-1.5"
                  />
                </div>
                {detail.candidate_full_pole_observations &&
                  detail.candidate_full_pole_observations.length > 1 && (
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="text-[11px] text-muted-foreground">
                        Switch Full-Pole Image Frame:
                      </span>
                      <select
                        value={selectedFrameOverride}
                        onChange={(e) => setSelectedFrameOverride(e.target.value)}
                        className="rounded border bg-background px-2 py-1 font-mono text-[11px]"
                      >
                        <option value="">Keep Selected Canonical Image</option>
                        {detail.candidate_full_pole_observations
                          .filter((c) => c.crop_path)
                          .slice(0, 8)
                          .map((c) => (
                            <option key={c.frame_index} value={String(c.frame_index)}>
                              Frame #{c.frame_index} (quality {Number(c.quality_score || 0).toFixed(2)})
                            </option>
                          ))}
                      </select>
                    </div>
                  )}
                <div className="flex flex-wrap items-center gap-2">
                  <Button size="xs" onClick={() => void submit("approved")}>
                    Confirm Prediction
                  </Button>
                  <Button size="xs" variant="outline" onClick={() => void submit("corrected")}>
                    Save Review Corrections
                  </Button>
                  <Button size="xs" variant="outline" onClick={() => void submit("flagged_duplicate")}>
                    Flag Duplicate Pole
                  </Button>
                  <Button size="xs" variant="outline" onClick={() => void submit("unresolved")}>
                    Mark Unresolved
                  </Button>
                  <Button size="xs" variant="destructive" onClick={() => void submit("rejected")}>
                    Reject
                  </Button>
                  <Link href={`/surveys/${surveyId}?tab=exports`} className="ml-auto">
                    <Button size="xs" variant="secondary">
                      Go to Exports & Regenerate
                    </Button>
                  </Link>
                </div>
              </div>

              {detail.reviews.length > 0 && (
                <div className="space-y-1 border-t pt-2 text-[11px]">
                  <div className="font-semibold text-muted-foreground uppercase">Audit Trail</div>
                  {detail.reviews.map((r) => (
                    <div key={r.id} className="rounded bg-muted/40 px-2 py-1">
                      <strong>{r.decision}</strong> by {r.reviewer} ({new Date(r.created_at).toLocaleString()})
                      {r.reviewed_class ? ` · class=${r.reviewed_class}` : ""}
                      {r.notes ? ` · ${r.notes}` : ""}
                    </div>
                  ))}
                </div>
              )}
            </CardContent>
          </Card>
        )}
      </div>
    </div>
  );
}
