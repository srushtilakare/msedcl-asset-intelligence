import { apiRequest, buildApiUrl } from "./api";
import type {
  GeolocationContextResponse,
  PhysicalAssetDetail,
  PhysicalAssetSummary,
} from "@/types";

export const assetService = {
  listSurveyAssets(surveyId: string): Promise<PhysicalAssetSummary[]> {
    return apiRequest(`/surveys/${surveyId}/assets`);
  },

  listReviewRequiredAssets(surveyId: string): Promise<PhysicalAssetSummary[]> {
    return apiRequest(`/surveys/${surveyId}/assets/review-required`);
  },

  getAssetDetails(assetId: string): Promise<PhysicalAssetDetail> {
    return apiRequest(`/assets/${assetId}`);
  },

  getGeolocationContext(
    assetId: string,
    windowSize: 6 | 15 | 30 | 60 = 6
  ): Promise<GeolocationContextResponse> {
    return apiRequest(`/assets/${assetId}/geolocation-context?window=${windowSize}`);
  },

  getAssetImageUrl(
    assetId: string,
    viewType:
      | "top_view"
      | "front_view"
      | "classification_view"
      | "full_view"
      | "original_full_view"
      | "material_view"
      | "annotated_frame"
  ): string {
    return buildApiUrl(`/assets/${assetId}/images/${viewType}`);
  },

  submitReview(
    assetId: string,
    payload: {
      reviewer: string;
      decision: "approved" | "corrected" | "rejected" | "flagged_duplicate" | "unresolved";
      reviewed_class?: string;
      reviewed_latitude?: number;
      reviewed_longitude?: number;
      reviewed_material?: string;
      reviewed_top_view_frame?: number;
      reviewed_classification_view_frame?: number;
      reviewed_classification_image_path?: string;
      reviewed_top_view_image_path?: string;
      reviewed_full_view_image_path?: string;
      reviewed_front_view_image_path?: string;
      notes?: string;
    }
  ): Promise<{ review_id: string; physical_asset_id: string; decision: string; created_at: string }> {
    return apiRequest(`/assets/${assetId}/review`, {
      method: "POST",
      body: JSON.stringify(payload),
    });
  },

  listDetections(
    surveyId: string,
    page = 1,
    pageSize = 50
  ): Promise<{ total: number; items: Array<Record<string, unknown>> }> {
    return apiRequest(`/surveys/${surveyId}/detections?page=${page}&page_size=${pageSize}`);
  },

  listTracks(
    surveyId: string
  ): Promise<{ total_tracks: number; tracks: Array<Record<string, unknown>> }> {
    return apiRequest(`/surveys/${surveyId}/tracks`);
  },

  getEvidenceFrameUrl(surveyId: string, filePath: string): string {
    return buildApiUrl(`/surveys/${surveyId}/evidence-frame?path=${encodeURIComponent(filePath)}`);
  },
};
