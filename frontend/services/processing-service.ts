import { apiRequest, buildApiUrl } from "./api";
import type {
  AnnotatedVideoOverlaysResponse,
  AnnotatedVideoStatusResponse,
  DirectoryBrowseResult,
  InputValidationManifest,
  LiveInferenceStatus,
  MultiViewPreviewResponse,
  ProcessingJob,
  ProcessSurveyPayload,
  SamplingEstimateResponse,
  SessionManifestResponse,
  SurveyRun,
} from "@/types";

export const processingService = {
  browseDirectory(path?: string): Promise<DirectoryBrowseResult> {
    const query = path ? `?path=${encodeURIComponent(path)}` : "";
    return apiRequest(`/filesystem/browse${query}`);
  },

  registerInputFolder(
    surveyId: string,
    folderPath: string,
    options?: {
      input_type?: "video_srt" | "geotagged_images";
      image_processing_mode?: "individual_pole_images" | "original_scene_images" | "multi_view_dji_images";
      recursive_scan?: boolean;
    }
  ): Promise<SurveyRun> {
    return apiRequest(`/surveys/${surveyId}/input-folder`, {
      method: "POST",
      body: JSON.stringify({
        folder_path: folderPath,
        ...(options?.input_type ? { input_type: options.input_type } : {}),
        ...(options?.image_processing_mode ? { image_processing_mode: options.image_processing_mode } : {}),
        ...(options?.recursive_scan !== undefined ? { recursive_scan: options.recursive_scan } : {}),
      }),
    });
  },

  scanInputFolder(
    surveyId: string,
    params?: { recursive?: boolean; image_processing_mode?: string }
  ): Promise<InputValidationManifest> {
    const sp = new URLSearchParams();
    if (params?.recursive !== undefined) sp.set("recursive", String(params.recursive));
    if (params?.image_processing_mode) sp.set("image_processing_mode", params.image_processing_mode);
    const qs = sp.toString() ? `?${sp.toString()}` : "";
    return apiRequest(`/surveys/${surveyId}/scan${qs}`, { method: "POST" });
  },

  getInputValidation(surveyId: string): Promise<InputValidationManifest> {
    return apiRequest(`/surveys/${surveyId}/input-validation`);
  },

  previewMultiViewGrouping(
    surveyId: string,
    params?: { recursive?: boolean; dji_top_view_pitch_min?: number; dji_top_view_pitch_max?: number }
  ): Promise<MultiViewPreviewResponse> {
    const sp = new URLSearchParams();
    if (params?.recursive !== undefined) sp.set("recursive", String(params.recursive));
    if (params?.dji_top_view_pitch_min !== undefined) sp.set("dji_top_view_pitch_min", String(params.dji_top_view_pitch_min));
    if (params?.dji_top_view_pitch_max !== undefined) sp.set("dji_top_view_pitch_max", String(params.dji_top_view_pitch_max));
    const qs = sp.toString() ? `?${sp.toString()}` : "";
    return apiRequest(`/surveys/${surveyId}/multi-view-preview${qs}`, { method: "POST" });
  },

  getSessions(surveyId: string): Promise<SessionManifestResponse> {
    return apiRequest(`/surveys/${surveyId}/sessions`);
  },

  startProcessing(
    surveyId: string,
    payload: ProcessSurveyPayload
  ): Promise<ProcessingJob> {
    return apiRequest(`/surveys/${surveyId}/process`, {
      method: "POST",
      body: JSON.stringify(payload),
    });
  },

  resumeProcessing(
    surveyId: string,
    payload: ProcessSurveyPayload
  ): Promise<ProcessingJob> {
    return apiRequest(`/surveys/${surveyId}/resume`, {
      method: "POST",
      body: JSON.stringify(payload),
    });
  },

  retryProcessing(
    surveyId: string,
    payload: ProcessSurveyPayload
  ): Promise<ProcessingJob> {
    return apiRequest(`/surveys/${surveyId}/retry`, {
      method: "POST",
      body: JSON.stringify(payload),
    });
  },

  listSurveyJobs(surveyId: string): Promise<ProcessingJob[]> {
    return apiRequest(`/surveys/${surveyId}/jobs`);
  },

  getJob(jobId: string): Promise<ProcessingJob> {
    return apiRequest(`/jobs/${jobId}`);
  },

  cancelJob(jobId: string): Promise<ProcessingJob> {
    return apiRequest(`/jobs/${jobId}/cancel`, { method: "POST" });
  },

  getJobLogs(jobId: string, tail = 200): Promise<{ job_id: string; lines: string[] }> {
    return apiRequest(`/jobs/${jobId}/logs?tail=${tail}`);
  },

  getSessionVideoUrl(surveyId: string, sessionId: string, preview = false): string {
    return buildApiUrl(
      `/surveys/${surveyId}/sessions/${sessionId}/video?preview=${preview ? "true" : "false"}`
    );
  },

  generateBrowserPreview(
    surveyId: string,
    sessionId: string
  ): Promise<{ session_id: string; preview_available: boolean; preview_size_bytes: number; note: string }> {
    return apiRequest(`/surveys/${surveyId}/sessions/${sessionId}/generate-preview`, {
      method: "POST",
    });
  },

  getSessionTelemetry(
    surveyId: string,
    sessionId: string,
    params: { page?: number; page_size?: number; search?: string; clip?: string; frame?: number }
  ): Promise<{
    session_id: string;
    page: number;
    page_size: number;
    total: number;
    total_pages: number;
    items: Array<Record<string, unknown>>;
  }> {
    const sp = new URLSearchParams();
    if (params.page) sp.set("page", String(params.page));
    if (params.page_size) sp.set("page_size", String(params.page_size));
    if (params.search) sp.set("search", params.search);
    if (params.clip) sp.set("clip", params.clip);
    if (params.frame !== undefined) sp.set("frame", String(params.frame));
    return apiRequest(`/surveys/${surveyId}/sessions/${sessionId}/telemetry?${sp.toString()}`);
  },

  lookupFrameTelemetry(
    surveyId: string,
    sessionId: string,
    params: { timestamp_ms?: number; frame_index?: number }
  ): Promise<Record<string, unknown>> {
    const sp = new URLSearchParams();
    if (params.timestamp_ms !== undefined) sp.set("timestamp_ms", String(params.timestamp_ms));
    if (params.frame_index !== undefined) sp.set("frame_index", String(params.frame_index));
    return apiRequest(`/surveys/${surveyId}/sessions/${sessionId}/frame-lookup?${sp.toString()}`);
  },

  getSessionArtifactDownloadUrl(
    surveyId: string,
    sessionId: string,
    kind:
      | "merged_video"
      | "master_srt"
      | "master_telemetry"
      | "frame_mapping"
      | "video_merge_report"
      | "srt_merge_report"
      | "sync_report"
  ): string {
    return buildApiUrl(`/surveys/${surveyId}/sessions/${sessionId}/download/${kind}`);
  },

  getLiveInferenceStatus(surveyId: string): Promise<LiveInferenceStatus> {
    return apiRequest(`/surveys/${surveyId}/live-inference`);
  },

  getLiveInferenceFrameUrl(surveyId: string, frameSeq: number, raw = false): string {
    return buildApiUrl(`/surveys/${surveyId}/live-inference/frame?seq=${frameSeq}${raw ? "&raw=true" : ""}`);
  },

  getLiveInferenceCropUrl(surveyId: string, cropPath: string): string {
    return buildApiUrl(
      `/surveys/${surveyId}/live-inference/crop?path=${encodeURIComponent(cropPath)}`
    );
  },

  getSamplingEstimate(
    surveyId: string,
    params: {
      target_sampling_fps?: number | null;
      sampling_mode?: string;
      sample_interval?: number;
      max_duration_seconds?: number | null;
      max_frames?: number | null;
    }
  ): Promise<SamplingEstimateResponse> {
    const sp = new URLSearchParams();
    if (params.target_sampling_fps !== undefined && params.target_sampling_fps !== null) {
      sp.set("target_sampling_fps", String(params.target_sampling_fps));
    }
    if (params.sampling_mode) sp.set("sampling_mode", params.sampling_mode);
    if (params.sample_interval) sp.set("sample_interval", String(params.sample_interval));
    if (params.max_duration_seconds) sp.set("max_duration_seconds", String(params.max_duration_seconds));
    if (params.max_frames) sp.set("max_frames", String(params.max_frames));
    return apiRequest(`/surveys/${surveyId}/sampling-estimate?${sp.toString()}`);
  },

  getAnnotatedVideoStatus(surveyId: string): Promise<AnnotatedVideoStatusResponse> {
    return apiRequest(`/surveys/${surveyId}/annotated-video/status`);
  },

  getAnnotatedVideoOverlays(surveyId: string): Promise<AnnotatedVideoOverlaysResponse> {
    return apiRequest(`/surveys/${surveyId}/annotated-video/overlays`);
  },

  getAnnotatedVideoStreamUrl(surveyId: string, partial = false, cacheBust?: string | number): string {
    const q = new URLSearchParams();
    if (partial) q.set("partial", "true");
    if (cacheBust !== undefined) q.set("v", String(cacheBust));
    const qs = q.toString();
    return buildApiUrl(`/surveys/${surveyId}/annotated-video${qs ? `?${qs}` : ""}`);
  },

  getAnnotatedVideoSegmentUrl(surveyId: string, segmentIndex: number): string {
    return buildApiUrl(`/surveys/${surveyId}/annotated-video/segments/${segmentIndex}`);
  },

  getPartialAnnotatedVideoDownloadUrl(surveyId: string): string {
    return buildApiUrl(`/surveys/${surveyId}/annotated-video/partial/download`);
  },

  getFinalAnnotatedVideoDownloadUrl(surveyId: string): string {
    return buildApiUrl(`/surveys/${surveyId}/exports/annotated_video/download`);
  },

  getMergedVideoDownloadUrl(surveyId: string, sessionId?: string): string {
    const qs = sessionId ? `?session_id=${encodeURIComponent(sessionId)}` : "";
    return buildApiUrl(`/surveys/${surveyId}/merged-video/download${qs}`);
  },

  reconstructAnnotatedVideo(
    surveyId: string,
    payload: { resolution_preset?: "720p" | "1080p" | "source"; timing_mode?: "source_duration" | "accelerated" } = {}
  ): Promise<{ survey_run_id: string; reconstructed: boolean; metadata: Record<string, unknown> }> {
    return apiRequest(`/surveys/${surveyId}/annotated-video/reconstruct`, {
      method: "POST",
      body: JSON.stringify(payload),
    });
  },
};
