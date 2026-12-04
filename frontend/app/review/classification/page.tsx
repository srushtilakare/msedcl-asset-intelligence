"use client";

import React from "react";
import Link from "next/link";
import { ShieldCheck } from "lucide-react";
import { Button } from "@/components/ui/button";
import { EmptyState } from "@/components/shared/EmptyState";
import { SurveySelectorBar } from "@/components/shared/SurveySelectorBar";
import { useSurveyContext } from "@/components/layout/SurveyContext";
import { ClassificationReviewPanel } from "@/components/review/ClassificationReviewPanel";

export default function ClassificationReviewPage() {
  const { context } = useSurveyContext();

  return (
    <div className="space-y-4">
      <div>
        <h1 className="text-xl font-bold tracking-tight">Classification & Quality Review</h1>
        <p className="text-xs text-muted-foreground">
          Inspect hierarchical ConvNeXt predictions (11kV, 33kV, DTC, LT), HT/LT mismatch warnings, and record manual audit decisions.
        </p>
      </div>

      <SurveySelectorBar />

      {!context.surveyId ? (
        <EmptyState
          icon={ShieldCheck}
          title="No survey run selected"
          description="Select a survey run above to review classification results."
          action={
            <Link href="/surveys">
              <Button size="sm">Open Survey Runs</Button>
            </Link>
          }
        />
      ) : (
        <ClassificationReviewPanel surveyId={context.surveyId} />
      )}
    </div>
  );
}
