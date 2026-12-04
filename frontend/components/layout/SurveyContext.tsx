"use client";

import React, { createContext, useCallback, useContext, useMemo, useSyncExternalStore } from "react";
import {
  emptySubscribe,
  EMPTY_SURVEY_CONTEXT,
  getHydratedClientSnapshot,
  getHydratedServerSnapshot,
  normalizeSurveyContext,
  surveyContextStore,
  type ActiveSurveyContextState,
} from "@/lib/storage";

export type { ActiveSurveyContextState };

interface SurveyContextValue {
  context: ActiveSurveyContextState;
  hydrated: boolean;
  setContext: (next: ActiveSurveyContextState) => void;
  patchContext: (partial: Partial<ActiveSurveyContextState>) => void;
  clearContext: () => void;
}

const SurveyContext = createContext<SurveyContextValue>({
  context: EMPTY_SURVEY_CONTEXT,
  hydrated: false,
  setContext: () => {},
  patchContext: () => {},
  clearContext: () => {},
});

export function SurveyContextProvider({ children }: { children: React.ReactNode }) {
  const context = useSyncExternalStore(
    surveyContextStore.subscribe,
    surveyContextStore.getSnapshot,
    surveyContextStore.getServerSnapshot
  );

  const hydrated = useSyncExternalStore(
    emptySubscribe,
    getHydratedClientSnapshot,
    getHydratedServerSnapshot
  );

  const setContext = useCallback((next: ActiveSurveyContextState) => {
    const normalized = normalizeSurveyContext(next);
    if (Object.keys(normalized).length === 0) {
      surveyContextStore.clearValue();
      return;
    }
    surveyContextStore.setValue(normalized);
  }, []);

  const patchContext = useCallback((partial: Partial<ActiveSurveyContextState>) => {
    surveyContextStore.setValue((prev) => normalizeSurveyContext({ ...prev, ...partial }));
  }, []);

  const clearContext = useCallback(() => {
    surveyContextStore.clearValue();
  }, []);

  const value = useMemo(
    () => ({
      context,
      hydrated,
      setContext,
      patchContext,
      clearContext,
    }),
    [context, hydrated, setContext, patchContext, clearContext]
  );

  return <SurveyContext.Provider value={value}>{children}</SurveyContext.Provider>;
}

export function useSurveyContext() {
  return useContext(SurveyContext);
}
