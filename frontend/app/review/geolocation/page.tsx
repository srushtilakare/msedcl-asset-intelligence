"use client";

import React from "react";
import Link from "next/link";
import { MapPin } from "lucide-react";
import { Button } from "@/components/ui/button";
import { EmptyState } from "@/components/shared/EmptyState";
import { SurveySelectorBar } from "@/components/shared/SurveySelectorBar";
import { useSurveyContext } from "@/components/layout/SurveyContext";
import { GeolocationReviewPanel } from "@/components/review/GeolocationReviewPanel";

export default function GeolocationReviewPage() {
  const { context } = useSurveyContext();

  return (
    <div className="space-y-4">
      <div>
        <h1 className="text-xl font-bold tracking-tight">Geolocation Review</h1>
        <p className="text-xs text-muted-foreground">
          Verify top-view selections, inspect neighbouring GPS clusters (±6/15/30/60 SRT entries), and record verified coordinates.
        </p>
      </div>

      <SurveySelectorBar />

      {!context.surveyId ? (
        <EmptyState
          icon={MapPin}
          title="No survey run selected"
          description="Select a survey run above to review pole-specific coordinate estimates."
          action={
            <Link href="/surveys">
              <Button size="sm">Open Survey Runs</Button>
            </Link>
          }
        />
      ) : (
        <GeolocationReviewPanel surveyId={context.surveyId} />
      )}
    </div>
  );
}
