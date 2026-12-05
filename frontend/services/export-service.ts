import { apiRequest, buildApiUrl } from "./api";
import type { ExportArtifact, FinalExportsSummary } from "@/types";

export const exportService = {
  listExports(surveyId: string): Promise<ExportArtifact[]> {
    return apiRequest(`/surveys/${surveyId}/exports`);
  },

  listAllArtifacts(surveyId: string): Promise<{
    survey_run_id: string;
    artifacts: Array<{
      name: string;
      category: string;
      session_id: string | null;
      available: boolean;
      file_size_bytes: number;
      download_url: string | null;
    }>;
  }> {
    return apiRequest(`/surveys/${surveyId}/artifacts`);
  },

  getFinalExports(surveyId: string): Promise<FinalExportsSummary> {
    return apiRequest(`/surveys/${surveyId}/final-exports`);
  },

  previewFinalCategoryExcel(
    surveyId: string,
    category: "HT" | "LT" | "DTC" | "HTLT",
    limit = 50
  ): Promise<{
    survey_run_id: string;
    category: string;
    filename: string;
    sheet_name: string;
    column_count: number;
    headers: string[];
    total_rows: number;
    rows: Array<Record<string, unknown>>;
  }> {
    return apiRequest(`/surveys/${surveyId}/final-exports/preview/${category}?limit=${limit}`);
  },

  getFinalExportDownloadUrl(surveyId: string, artifactKey: string): string {
    return buildApiUrl(`/surveys/${surveyId}/final-exports/download/${artifactKey}`);
  },

  getExcelPreview(surveyId: string): Promise<{
    survey_run_id: string;
    workbook_exists: boolean;
    workbook_size_bytes: number;
    sheets: string[];
    columns: Array<{ key: string; header: string; width?: number }>;
    total_rows: number;
    review_required_rows: number;
    rows: Array<Record<string, unknown>>;
  }> {
    return apiRequest(`/surveys/${surveyId}/excel-preview`);
  },

  regenerateExports(
    surveyId: string,
    exportPolicy: "draft_include_proposed" | "approved_only" = "draft_include_proposed"
  ): Promise<{ survey_run_id: string; regenerated: boolean; exports: Record<string, unknown> }> {
    return apiRequest(`/surveys/${surveyId}/exports/regenerate`, {
      method: "POST",
      body: JSON.stringify({ export_policy: exportPolicy }),
    });
  },

  getReport(surveyId: string): Promise<Record<string, unknown>> {
    return apiRequest(`/surveys/${surveyId}/report`);
  },

  getDownloadUrl(
    surveyId: string,
    format: "xlsx" | "csv" | "kml" | "geojson" | "json" | "report" | "annotated_video"
  ): string {
    return buildApiUrl(`/surveys/${surveyId}/exports/${format}/download`);
  },

  getGeoJson(surveyId: string): Promise<{
    type: string;
    metadata?: Record<string, unknown>;
    features: Array<{
      type: string;
      geometry: { type: string; coordinates: [number, number] };
      properties: Record<string, unknown>;
    }>;
  }> {
    return apiRequest(`/surveys/${surveyId}/exports/geojson/download`);
  },
};
