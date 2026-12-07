import { apiRequest } from "./api";
import type {
  DashboardSummary,
  Feeder,
  Substation,
  SurveyDetails,
  SurveyListItem,
  SurveyRun,
  Workspace,
} from "@/types";

export const surveyService = {
  getDashboard(): Promise<DashboardSummary> {
    return apiRequest("/dashboard");
  },

  listSubstations(): Promise<Substation[]> {
    return apiRequest("/substations");
  },

  getSubstation(id: string): Promise<Substation> {
    return apiRequest(`/substations/${id}`);
  },

  createSubstation(data: { name: string; code?: string }): Promise<Substation> {
    return apiRequest("/substations", {
      method: "POST",
      body: JSON.stringify(data),
    });
  },

  updateSubstation(
    id: string,
    data: { name?: string; code?: string }
  ): Promise<Substation> {
    return apiRequest(`/substations/${id}`, {
      method: "PATCH",
      body: JSON.stringify(data),
    });
  },

  listFeeders(substationId: string): Promise<Feeder[]> {
    return apiRequest(`/substations/${substationId}/feeders`);
  },

  getFeeder(feederId: string): Promise<Feeder> {
    return apiRequest(`/feeders/${feederId}`);
  },

  createFeeder(
    substationId: string,
    data: { name: string; code?: string }
  ): Promise<Feeder> {
    return apiRequest(`/substations/${substationId}/feeders`, {
      method: "POST",
      body: JSON.stringify(data),
    });
  },

  updateFeeder(
    feederId: string,
    data: { name?: string; code?: string }
  ): Promise<Feeder> {
    return apiRequest(`/feeders/${feederId}`, {
      method: "PATCH",
      body: JSON.stringify(data),
    });
  },

  getWorkspace(workspaceId: string): Promise<Workspace> {
    return apiRequest(`/workspaces/${workspaceId}`);
  },

  listWorkspaceSurveys(workspaceId: string): Promise<SurveyRun[]> {
    return apiRequest(`/workspaces/${workspaceId}/surveys`);
  },

  createSurveyRun(
    workspaceId: string,
    data: {
      name: string;
      input_type?: "video_srt" | "geotagged_images";
      image_processing_mode?: "individual_pole_images" | "original_scene_images" | null;
      recursive_scan?: boolean;
    }
  ): Promise<SurveyRun> {
    return apiRequest(`/workspaces/${workspaceId}/surveys`, {
      method: "POST",
      body: JSON.stringify(data),
    });
  },

  listAllSurveys(): Promise<SurveyListItem[]> {
    return apiRequest("/surveys");
  },

  getSurveyDetails(surveyId: string): Promise<SurveyDetails> {
    return apiRequest(`/surveys/${surveyId}`);
  },
};
