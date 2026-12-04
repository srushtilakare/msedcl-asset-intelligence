"use client";

import React from "react";
import Link from "next/link";
import { FileSpreadsheet } from "lucide-react";
import { Button } from "@/components/ui/button";
import { EmptyState } from "@/components/shared/EmptyState";
import { SurveySelectorBar } from "@/components/shared/SurveySelectorBar";
import { useSurveyContext } from "@/components/layout/SurveyContext";
import { ExportsAndExcelPanel } from "@/components/exports/ExportsAndExcelPanel";

export default function ReportsExportsPage() {
  const { context } = useSurveyContext();

  return (
    <div className="space-y-4">
      <div>
        <h1 className="text-xl font-bold tracking-tight">Reports, Excel & GIS Exports</h1>
        <p className="text-xs text-muted-foreground">
          Preview the 5-sheet Excel inventory, regenerate workbooks after manual review, inspect the offline GIS map, and download survey artifacts.
        </p>
      </div>

      <SurveySelectorBar />

      {!context.surveyId ? (
        <EmptyState
          icon={FileSpreadsheet}
          title="No survey run selected"
          description="Select a survey run above to preview and download its Excel, CSV, KML, GeoJSON, and processing report artifacts."
          action={
            <Link href="/surveys">
              <Button size="sm">Open Survey Runs</Button>
            </Link>
          }
        />
      ) : (
        <ExportsAndExcelPanel surveyId={context.surveyId} />
      )}
    </div>
  );
}
