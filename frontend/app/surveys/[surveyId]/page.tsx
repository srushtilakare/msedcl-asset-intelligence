"use client";

import React, { Suspense, useCallback, useEffect, useState } from "react";
import { useParams, usePathname, useRouter, useSearchParams } from "next/navigation";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { StatusBadge } from "@/components/shared/StatusBadge";
import { InputValidationPanel } from "@/components/input/InputValidationPanel";
import { ProcessingMonitorPanel } from "@/components/processing/ProcessingMonitorPanel";
import { LiveInferencePanel } from "@/components/processing/LiveInferencePanel";
import { VideoTelemetryPanel } from "@/components/video/VideoTelemetryPanel";
import { AssetInventoryPanel } from "@/components/assets/AssetInventoryPanel";
import { GeolocationReviewPanel } from "@/components/review/GeolocationReviewPanel";
import { ClassificationReviewPanel } from "@/components/review/ClassificationReviewPanel";
import { ExportsAndExcelPanel } from "@/components/exports/ExportsAndExcelPanel";
import { useSurveyContext } from "@/components/layout/SurveyContext";
import { surveyService } from "@/services/survey-service";
import type { SurveyDetails } from "@/types";

type TabId =
  | "overview"
  | "input"
  | "processing"
  | "live"
  | "video"
  | "assets"
  | "review"
  | "exports";

const TABS: Array<{ id: TabId; label: string }> = [
  { id: "overview", label: "Overview" },
  { id: "input", label: "Input Data" },
  { id: "processing", label: "Processing" },
  { id: "live", label: "Live Inference" },
  { id: "video", label: "Video & Telemetry" },
  { id: "assets", label: "Assets" },
  { id: "review", label: "Review" },
  { id: "exports", label: "Exports" },
];

function SurveyWorkspaceContent() {
  const params = useParams<{ surveyId: string }>();
  const searchParams = useSearchParams();
  const router = useRouter();
  const pathname = usePathname();
  const surveyId = params.surveyId;
  const { setContext } = useSurveyContext();

  const rawTab = searchParams.get("tab");
  const activeTab: TabId =
    rawTab && TABS.some((t) => t.id === rawTab) ? (rawTab as TabId) : "overview";
  const [reviewSubTab, setReviewSubTab] = useState<"geo" | "cls">("geo");
  const [survey, setSurvey] = useState<SurveyDetails | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const handleSelectTab = useCallback(
    (tab: TabId) => {
      const nextParams = new URLSearchParams(searchParams.toString());
      if (tab === "overview") {
        nextParams.delete("tab");
      } else {
        nextParams.set("tab", tab);
      }
      const qs = nextParams.toString();
      router.replace(qs ? `${pathname}?${qs}` : pathname, { scroll: false });
    },
    [pathname, router, searchParams]
  );

  const load = useCallback(async () => {
    try {
      const d = await surveyService.getSurveyDetails(surveyId);
      setSurvey(d);
      setError(null);
      setContext({
        substationId: d.substation.id,
        substationName: d.substation.name,
        feederId: d.feeder.id,
        feederName: d.feeder.name,
        workspaceId: d.workspace.id,
        networkType: d.workspace.network_type,
        surveyId: d.id,
        surveyName: d.name,
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load survey details.");
    } finally {
      setLoading(false);
    }
  }, [surveyId, setContext]);

  useEffect(() => {
    void Promise.resolve().then(() => load());
  }, [load]);

  if (loading && !survey) {
    return <p className="py-10 text-center text-xs text-muted-foreground">Loading survey workspace...</p>;
  }

  if (error || !survey) {
    return (
      <div className="rounded-md border border-red-200 bg-red-50 p-4 text-xs text-red-700">
        {error || "Survey run not found."}
      </div>
    );
  }

  const visibleTabs = survey.input_type === "geotagged_images"
    ? TABS.filter((t) => t.id !== "video" && t.id !== "live")
    : TABS;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <div className="flex items-center gap-2">
            <h1 className="text-xl font-bold tracking-tight">{survey.name}</h1>
            <StatusBadge status={survey.latest_job?.status || survey.status} />
            <span className="rounded border bg-secondary px-2 py-0.5 text-[11px] font-semibold">
              {survey.workspace.network_type} Workspace
            </span>
            <span className="rounded border bg-muted px-2 py-0.5 text-[11px] font-medium">
              {survey.input_type === "geotagged_images"
                ? `Geotagged Images (${survey.image_processing_mode === "original_scene_images" ? "Scene Detection" : "Individual Poles"})`
                : "Video + SRT"}
            </span>
          </div>
          <p className="text-xs text-muted-foreground">
            {survey.substation.name} / {survey.feeder.name} · Run ID:{" "}
            <span className="font-mono">{survey.id}</span>
          </p>
        </div>
      </div>

      {/* Workspace Tabs */}
      <div className="flex flex-wrap gap-1 border-b pb-2" role="tablist">
        {visibleTabs.map((t) => (
          <button
            key={t.id}
            role="tab"
            aria-selected={activeTab === t.id}
            type="button"
            onClick={() => handleSelectTab(t.id)}
            className={`rounded-md px-3 py-1.5 text-xs font-semibold transition-colors ${
              activeTab === t.id
                ? "bg-primary text-primary-foreground"
                : "text-muted-foreground hover:bg-muted hover:text-foreground"
            }`}
          >
            {t.label}
          </button>
        ))}
      </div>

      {activeTab === "overview" && (
        <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-4">
          <Card size="sm">
            <CardHeader className="pb-1">
              <CardDescription className="text-xs">Input Folder</CardDescription>
              <CardTitle className="truncate font-mono text-xs">
                {survey.source_folder || "Not registered"}
              </CardTitle>
            </CardHeader>
            <CardContent className="text-[11px] text-muted-foreground">
              <button
                type="button"
                className="text-primary hover:underline"
                onClick={() => handleSelectTab("input")}
              >
                Manage input folder & validation →
              </button>
            </CardContent>
          </Card>

          <Card size="sm">
            <CardHeader className="pb-1">
              <CardDescription className="text-xs">
                {survey.input_type === "geotagged_images" ? "Input Mode" : "Recording Sessions"}
              </CardDescription>
              <CardTitle className="text-2xl font-bold tabular-nums">
                {survey.input_type === "geotagged_images"
                  ? survey.image_processing_mode === "original_scene_images"
                    ? "Scene"
                    : "Individual"
                  : survey.sessions_count}
              </CardTitle>
            </CardHeader>
            <CardContent className="text-[11px] text-muted-foreground">
              {survey.input_type === "geotagged_images" ? (
                <button
                  type="button"
                  className="text-primary hover:underline"
                  onClick={() => handleSelectTab("input")}
                >
                  Inspect geotagged images →
                </button>
              ) : (
                <button
                  type="button"
                  className="text-primary hover:underline"
                  onClick={() => handleSelectTab("video")}
                >
                  Inspect video & master SRT →
                </button>
              )}
            </CardContent>
          </Card>

          <Card size="sm">
            <CardHeader className="pb-1">
              <CardDescription className="text-xs">Physical Assets</CardDescription>
              <CardTitle className="text-2xl font-bold tabular-nums">
                {survey.asset_count}
              </CardTitle>
            </CardHeader>
            <CardContent className="text-[11px] text-muted-foreground">
              {survey.review_required_count} requiring review ·{" "}
              <button
                type="button"
                className="text-primary hover:underline"
                onClick={() => handleSelectTab("assets")}
              >
                Open inventory →
              </button>
            </CardContent>
          </Card>

          <Card size="sm">
            <CardHeader className="pb-1">
              <CardDescription className="text-xs">Generated Exports</CardDescription>
              <CardTitle className="text-2xl font-bold tabular-nums">
                {survey.exports.length}
              </CardTitle>
            </CardHeader>
            <CardContent className="text-[11px] text-muted-foreground">
              <button
                type="button"
                className="text-primary hover:underline"
                onClick={() => handleSelectTab("exports")}
              >
                Preview Excel & GIS exports →
              </button>
            </CardContent>
          </Card>
        </div>
      )}

      {activeTab === "input" && (
        <InputValidationPanel
          surveyId={survey.id}
          initialFolder={survey.source_folder}
          initialInputType={survey.input_type}
          initialImageMode={survey.image_processing_mode}
          initialRecursiveScan={survey.recursive_scan}
          onFolderUpdated={() => void load()}
        />
      )}

      {activeTab === "processing" && (
        <ProcessingMonitorPanel
          surveyId={survey.id}
          hasSourceFolder={Boolean(survey.source_folder)}
          inputType={survey.input_type}
          imageProcessingMode={survey.image_processing_mode}
          recursiveScan={survey.recursive_scan}
          onJobFinished={() => void load()}
          onNavigateTab={(tab) => handleSelectTab(tab as TabId)}
        />
      )}

      {activeTab === "live" && (
        <LiveInferencePanel
          surveyId={survey.id}
          activeJobRunning={
            survey.latest_job?.status === "pending" || survey.latest_job?.status === "running"
          }
          onNavigateTab={(tab) => handleSelectTab(tab as TabId)}
        />
      )}

      {activeTab === "video" && <VideoTelemetryPanel surveyId={survey.id} />}

      {activeTab === "assets" && <AssetInventoryPanel surveyId={survey.id} />}

      {activeTab === "review" && (
        <div className="space-y-4">
          <div className="inline-flex rounded-lg border bg-card p-1">
            <button
              type="button"
              onClick={() => setReviewSubTab("geo")}
              className={`rounded-md px-3 py-1 text-xs font-semibold ${
                reviewSubTab === "geo"
                  ? "bg-primary text-primary-foreground"
                  : "text-muted-foreground"
              }`}
            >
              Geolocation & Top-View Review
            </button>
            <button
              type="button"
              onClick={() => setReviewSubTab("cls")}
              className={`rounded-md px-3 py-1 text-xs font-semibold ${
                reviewSubTab === "cls"
                  ? "bg-primary text-primary-foreground"
                  : "text-muted-foreground"
              }`}
            >
              Classification & Quality Review
            </button>
          </div>
          {reviewSubTab === "geo" ? (
            <GeolocationReviewPanel surveyId={survey.id} />
          ) : (
            <ClassificationReviewPanel surveyId={survey.id} />
          )}
        </div>
      )}

      {activeTab === "exports" && <ExportsAndExcelPanel surveyId={survey.id} />}
    </div>
  );
}

export default function SurveyWorkspacePage() {
  return (
    <Suspense fallback={<p className="py-8 text-center text-xs text-muted-foreground">Loading survey workspace...</p>}>
      <SurveyWorkspaceContent />
    </Suspense>
  );
}
