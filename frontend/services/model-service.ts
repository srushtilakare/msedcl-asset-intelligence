import { apiRequest, buildApiUrl } from "./api";
import type {
  ModelAvailabilityResponse,
  SystemDiagnostics,
  SystemSettingsResponse,
} from "@/types";

export const modelService = {
  checkAvailability(device = "cpu"): Promise<ModelAvailabilityResponse> {
    return apiRequest(`/models/availability?device=${encodeURIComponent(device)}`);
  },

  validateConfig(): Promise<{ valid: boolean; version?: string; model_count?: number; models?: string[]; error?: string }> {
    return apiRequest("/models/validate-config", { method: "POST" });
  },

  testLoadModel(
    modelName: string,
    device = "cpu"
  ): Promise<{ model_name: string; loaded: boolean; device?: string; model_version?: string; architecture?: string; input_size?: string; error?: string }> {
    return apiRequest(`/models/${encodeURIComponent(modelName)}/test-load?device=${encodeURIComponent(device)}`, {
      method: "POST",
    });
  },

  testInferSingleImage(
    modelName: string,
    payload: { image_path: string; device?: string; confidence_threshold?: number }
  ): Promise<Record<string, unknown>> {
    return apiRequest(`/models/${encodeURIComponent(modelName)}/test-infer`, {
      method: "POST",
      body: JSON.stringify(payload),
    });
  },

  getSettings(): Promise<SystemSettingsResponse> {
    return apiRequest("/settings");
  },

  updateSettings(payload: Partial<SystemSettingsResponse["runtime_configurable"]>): Promise<SystemSettingsResponse> {
    return apiRequest("/settings", {
      method: "PATCH",
      body: JSON.stringify(payload),
    });
  },

  getDiagnostics(): Promise<SystemDiagnostics> {
    return apiRequest("/diagnostics");
  },

  getDiagnosticsReportDownloadUrl(): string {
    return buildApiUrl("/diagnostics/report");
  },
};
