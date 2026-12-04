"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { useSurveyContext } from "@/components/layout/SurveyContext";
import { surveyService } from "@/services/survey-service";
import type { SurveyListItem } from "@/types";
import { Button } from "@/components/ui/button";

export function SurveySelectorBar({
  onSelectSurvey,
}: {
  onSelectSurvey?: (surveyId: string) => void;
}) {
  const { context, hydrated, setContext } = useSurveyContext();
  const [surveys, setSurveys] = useState<SurveyListItem[]>([]);

  useEffect(() => {
    if (!hydrated) return;
    let cancelled = false;
    surveyService
      .listAllSurveys()
      .then((list) => {
        if (cancelled) return;
        setSurveys(list);
        if (!context.surveyId && list.length > 0) {
          const s = list[0];
          setContext({
            substationId: s.substation_id,
            substationName: s.substation_name,
            feederId: s.feeder_id,
            feederName: s.feeder_name,
            workspaceId: s.workspace_id,
            networkType: s.network_type,
            surveyId: s.id,
            surveyName: s.name,
          });
          onSelectSurvey?.(s.id);
        }
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [hydrated, context.surveyId, setContext, onSelectSurvey]);

  return (
    <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border bg-card px-3 py-2.5 text-xs">
      <div className="flex flex-wrap items-center gap-2">
        <span className="font-semibold text-muted-foreground">Active Survey Run:</span>
        <select
          value={context.surveyId || ""}
          onChange={(e) => {
            const found = surveys.find((s) => s.id === e.target.value);
            if (found) {
              setContext({
                substationId: found.substation_id,
                substationName: found.substation_name,
                feederId: found.feeder_id,
                feederName: found.feeder_name,
                workspaceId: found.workspace_id,
                networkType: found.network_type,
                surveyId: found.id,
                surveyName: found.name,
              });
              onSelectSurvey?.(found.id);
            }
          }}
          className="rounded-md border bg-background px-2.5 py-1 text-xs font-medium"
        >
          {surveys.length === 0 ? (
            <option value="">No surveys created yet</option>
          ) : (
            surveys.map((s) => (
              <option key={s.id} value={s.id}>
                {s.substation_name} / {s.feeder_name} ({s.network_type}) — {s.name}
              </option>
            ))
          )}
        </select>
      </div>
      {context.surveyId && (
        <Link href={`/surveys/${context.surveyId}`}>
          <Button size="xs" variant="outline">
            Open Full Survey Workspace
          </Button>
        </Link>
      )}
    </div>
  );
}
