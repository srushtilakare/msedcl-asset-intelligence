import type { NetworkType } from "../types";

export interface ActiveSurveyContextState {
  substationId?: string;
  substationName?: string;
  feederId?: string;
  feederName?: string;
  workspaceId?: string;
  networkType?: NetworkType;
  surveyId?: string;
  surveyName?: string;
}

export const SURVEY_CONTEXT_STORAGE_KEY = "msedcl_active_survey_context_v1";
export const SIDEBAR_COLLAPSED_STORAGE_KEY = "msedcl_sidebar_collapsed_v1";
export const THEME_DARK_STORAGE_KEY = "msedcl_theme_dark_v1";

export const EMPTY_SURVEY_CONTEXT: ActiveSurveyContextState = {};

export interface LocalStorageStore<T> {
  subscribe: (listener: () => void) => () => void;
  getSnapshot: () => T;
  getServerSnapshot: () => T;
  setValue: (next: T | ((prev: T) => T)) => void;
  clearValue: () => void;
}

function getSafeLocalStorage(): Storage | null {
  if (typeof window === "undefined") return null;
  try {
    return window.localStorage;
  } catch {
    return null;
  }
}

export function normalizeSurveyContext(raw: unknown): ActiveSurveyContextState {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
    return EMPTY_SURVEY_CONTEXT;
  }
  const obj = raw as Record<string, unknown>;
  const cleaned: ActiveSurveyContextState = {};

  if (typeof obj.substationId === "string" && obj.substationId) cleaned.substationId = obj.substationId;
  if (typeof obj.substationName === "string" && obj.substationName) cleaned.substationName = obj.substationName;
  if (typeof obj.feederId === "string" && obj.feederId) cleaned.feederId = obj.feederId;
  if (typeof obj.feederName === "string" && obj.feederName) cleaned.feederName = obj.feederName;
  if (typeof obj.workspaceId === "string" && obj.workspaceId) cleaned.workspaceId = obj.workspaceId;
  if (obj.networkType === "HT" || obj.networkType === "LT") cleaned.networkType = obj.networkType;
  if (typeof obj.surveyId === "string" && obj.surveyId) cleaned.surveyId = obj.surveyId;
  if (typeof obj.surveyName === "string" && obj.surveyName) cleaned.surveyName = obj.surveyName;

  return Object.keys(cleaned).length === 0 ? EMPTY_SURVEY_CONTEXT : cleaned;
}

function parseSurveyContext(raw: string | null): ActiveSurveyContextState {
  if (!raw) return EMPTY_SURVEY_CONTEXT;
  try {
    return normalizeSurveyContext(JSON.parse(raw));
  } catch {
    return EMPTY_SURVEY_CONTEXT;
  }
}

function parseBooleanFlag(raw: string | null, fallback: boolean): boolean {
  if (raw === null) return fallback;
  if (raw === "true") return true;
  if (raw === "false") return false;
  try {
    const parsed = JSON.parse(raw);
    return typeof parsed === "boolean" ? parsed : fallback;
  } catch {
    return fallback;
  }
}

/**
 * Create a hydration-safe external store backed by localStorage.
 *
 * Server rendering and initial client hydration both receive `serverSnapshot`,
 * preventing SSR/client DOM mismatches while preserving persisted browser state.
 */
export function createLocalStorageStore<T>(
  key: string,
  serverSnapshot: T,
  parse: (raw: string | null, fallback: T) => T
): LocalStorageStore<T> {
  let hasCache = false;
  let cachedRaw: string | null = null;
  let cachedValue: T = serverSnapshot;
  const listeners = new Set<() => void>();

  const notify = () => {
    for (const listener of listeners) {
      listener();
    }
  };

  const handleStorageEvent = (event: StorageEvent) => {
    if (event.key === null || event.key === key) {
      hasCache = false;
      notify();
    }
  };

  const subscribe = (listener: () => void) => {
    listeners.add(listener);
    if (typeof window !== "undefined" && listeners.size === 1) {
      window.addEventListener("storage", handleStorageEvent);
    }
    return () => {
      listeners.delete(listener);
      if (typeof window !== "undefined" && listeners.size === 0) {
        window.removeEventListener("storage", handleStorageEvent);
      }
    };
  };

  const getServerSnapshot = () => serverSnapshot;

  const getSnapshot = (): T => {
    const storage = getSafeLocalStorage();
    if (!storage) return serverSnapshot;

    let raw: string | null = null;
    try {
      raw = storage.getItem(key);
    } catch {
      return serverSnapshot;
    }

    if (hasCache && raw === cachedRaw) {
      return cachedValue;
    }

    const parsed = parse(raw, serverSnapshot);
    hasCache = true;
    cachedRaw = raw;
    cachedValue = parsed;
    return cachedValue;
  };

  const setValue = (next: T | ((prev: T) => T)) => {
    const current = getSnapshot();
    const resolved =
      typeof next === "function" ? (next as (prev: T) => T)(current) : next;

    let serialized: string;
    try {
      serialized = JSON.stringify(resolved);
    } catch {
      return;
    }

    if (hasCache && serialized === cachedRaw) {
      return;
    }

    const storage = getSafeLocalStorage();
    if (storage) {
      try {
        storage.setItem(key, serialized);
      } catch {
        // Ignore storage quota / security restrictions
      }
    }

    hasCache = true;
    cachedRaw = serialized;
    cachedValue = resolved;
    notify();
  };

  const clearValue = () => {
    const storage = getSafeLocalStorage();
    if (storage) {
      try {
        storage.removeItem(key);
      } catch {
        // Ignore storage restrictions
      }
    }
    if (hasCache && cachedRaw === null && Object.is(cachedValue, serverSnapshot)) {
      return;
    }
    hasCache = true;
    cachedRaw = null;
    cachedValue = serverSnapshot;
    notify();
  };

  return {
    subscribe,
    getSnapshot,
    getServerSnapshot,
    setValue,
    clearValue,
  };
}

export const surveyContextStore = createLocalStorageStore<ActiveSurveyContextState>(
  SURVEY_CONTEXT_STORAGE_KEY,
  EMPTY_SURVEY_CONTEXT,
  (raw) => parseSurveyContext(raw)
);

export const sidebarCollapsedStore = createLocalStorageStore<boolean>(
  SIDEBAR_COLLAPSED_STORAGE_KEY,
  false,
  parseBooleanFlag
);

export const darkModeStore = createLocalStorageStore<boolean>(
  THEME_DARK_STORAGE_KEY,
  false,
  parseBooleanFlag
);

export function emptySubscribe(): () => void {
  return () => {};
}

export function getHydratedClientSnapshot(): boolean {
  return true;
}

export function getHydratedServerSnapshot(): boolean {
  return false;
}
