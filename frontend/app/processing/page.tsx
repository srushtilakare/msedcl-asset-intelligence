"use client";

import React, { Suspense, useEffect, useState } from "react";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { PlayCircle } from "lucide-react";
import { Button } from "@/components/ui/button";
import { EmptyState } from "@/components/shared/EmptyState";
import { SurveySelectorBar } from "@/components/shared/SurveySelectorBar";
import { useSurveyContext } from "@/components/layout/SurveyContext";
import { InputValidationPanel } from "@/components/input/InputValidationPanel";
import { ProcessingMonitorPanel } from "@/components/processing/ProcessingMonitorPanel";
import { LiveInferencePanel } from "@/components/processing/LiveInferencePanel";
import { surveyService } from "@/services/survey-service";
import type { SurveyDetails } from "@/types";

function ProcessingContent() {
  const searchParams = useSearchParams();
  const rawTab = searchParams.get("tab");
  const tab = rawTab === "input" ? "input" : rawTab === "live" ? "live" : "monitor";
  const { context } = useSurveyContext();
  const [details, setDetails] = useState<SurveyDetails | null>(null);

  useEffect(() => {
    if (!context.surveyId) {
      void Promise.resolve().then(() => setDetails(null));
      return;
    }
    surveyService.getSurveyDetails(context.surveyId).then(setDetails).catch(() => setDetails(null));
  }, [context.surveyId]);

  return (
    <div className="space-y-4">
      <div>
        <h1 className="text-xl font-bold tracking-tight">
          {tab === "input"
            ? "Input Data & Folder Validation"
            : tab === "live"
              ? "Live Inference Stream"
              : "Processing Monitor"}
        </h1>
        <p className="text-xs text-muted-foreground">
          Register drone survey folders, validate video-SRT pairs, configure parameters, and monitor real-time pipeline execution.
        </p>
      </div>

      <SurveySelectorBar />

      {!context.surveyId ? (
        <EmptyState
          icon={PlayCircle}
          title="No survey run selected"
          description="Create or select a survey run to register drone video folders and run processing."
          action={
            <Link href="/surveys">
              <Button size="sm">Open Survey Runs</Button>
            </Link>
          }
        />
      ) : tab === "input" ? (
        <InputValidationPanel
          surveyId={context.surveyId}
          initialFolder={details?.source_folder || null}
          onFolderUpdated={() => {
            if (context.surveyId) {
              surveyService.getSurveyDetails(context.surveyId).then(setDetails).catch(() => {});
            }
          }}
        />
      ) : tab === "live" ? (
        <LiveInferencePanel
          surveyId={context.surveyId}
          activeJobRunning={
            details?.latest_job?.status === "pending" ||
            details?.latest_job?.status === "running"
          }
        />
      ) : (
        <ProcessingMonitorPanel
          surveyId={context.surveyId}
          hasSourceFolder={Boolean(details?.source_folder)}
        />
      )}
    </div>
  );
}

export default function ProcessingPage() {
  return (
    <Suspense fallback={<p className="py-8 text-center text-xs text-muted-foreground">Loading processing view...</p>}>
      <ProcessingContent />
    </Suspense>
  );
}
