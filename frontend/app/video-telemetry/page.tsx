"use client";

import React from "react";
import Link from "next/link";
import { Video } from "lucide-react";
import { Button } from "@/components/ui/button";
import { EmptyState } from "@/components/shared/EmptyState";
import { SurveySelectorBar } from "@/components/shared/SurveySelectorBar";
import { useSurveyContext } from "@/components/layout/SurveyContext";
import { VideoTelemetryPanel } from "@/components/video/VideoTelemetryPanel";

export default function VideoTelemetryPage() {
  const { context } = useSurveyContext();

  return (
    <div className="space-y-4">
      <div>
        <h1 className="text-xl font-bold tracking-tight">Video & Telemetry Inspector</h1>
        <p className="text-xs text-muted-foreground">
          Inspect physically merged drone footage, synchronized frame telemetry, master SRT records, and sync quality metrics.
        </p>
      </div>

      <SurveySelectorBar />

      {!context.surveyId ? (
        <EmptyState
          icon={Video}
          title="No survey run selected"
          description="Select a survey run above to inspect its merged video and master SRT telemetry."
          action={
            <Link href="/surveys">
              <Button size="sm">Browse Survey Runs</Button>
            </Link>
          }
        />
      ) : (
        <VideoTelemetryPanel surveyId={context.surveyId} />
      )}
    </div>
  );
}
