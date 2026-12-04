"use client";

import React from "react";
import Link from "next/link";
import { RadioTower } from "lucide-react";
import { Button } from "@/components/ui/button";
import { EmptyState } from "@/components/shared/EmptyState";
import { SurveySelectorBar } from "@/components/shared/SurveySelectorBar";
import { useSurveyContext } from "@/components/layout/SurveyContext";
import { AssetInventoryPanel } from "@/components/assets/AssetInventoryPanel";

export default function AssetsPage() {
  const { context } = useSurveyContext();

  return (
    <div className="space-y-4">
      <div>
        <h1 className="text-xl font-bold tracking-tight">Unique Assets — Physical Pole Inventory</h1>
        <p className="text-xs text-muted-foreground">
          Consolidated unique physical electrical poles with independent top-view, electrical class, material, geolocation, source references, and review status.
        </p>
      </div>

      <SurveySelectorBar />

      {!context.surveyId ? (
        <EmptyState
          icon={RadioTower}
          title="No survey run selected"
          description="Select a survey run above to inspect its detected physical pole inventory."
          action={
            <Link href="/surveys">
              <Button size="sm">Open Survey Runs</Button>
            </Link>
          }
        />
      ) : (
        <AssetInventoryPanel surveyId={context.surveyId} />
      )}
    </div>
  );
}
