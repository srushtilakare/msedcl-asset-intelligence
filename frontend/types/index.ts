export type NetworkType = "HT" | "LT";
export type InputType = "video_srt" | "geotagged_images";
export type ImageProcessingMode =
  | "individual_pole_images"
  | "original_scene_images"
  | "multi_view_dji_images";

export type ProcessingStatus =
  | "created"
  | "pending"
  | "running"
  | "completed"
  | "failed"
  | "blocked"
  | "skipped"
  | "requires_review"
  | "cancelled";

export type CoordinateStatus =
  | "estimated"
  | "requires_review"
  | "unavailable"
  | "verified";

export type PoleClass = "11kv_pole" | "33kv_pole" | "dtc" | "lt_pole" | "ht_lt_composite";

export interface Substation {
  id: string;
  name: string;
  code: string | null;
  created_at: string;
}

export interface Workspace {
  id: string;
  feeder_id: string;
  network_type: NetworkType;
  created_at: string;
}

export interface Feeder {
  id: string;
  substation_id: string;
  name: string;
  code: string | null;
  created_at: string;
  workspaces: Workspace[];
}

export interface SurveyRun {
  id: string;
  workspace_id: string;
  name: string;
  source_folder: string | null;
  input_type?: InputType;
  image_processing_mode?: ImageProcessingMode | null;
  recursive_scan?: boolean;
  status: string;
  created_at: string;
}

export interface SurveyListItem {
  id: string;
  name: string;
  status: string;
  source_folder: string | null;
  input_type?: InputType;
  image_processing_mode?: ImageProcessingMode | null;
  recursive_scan?: boolean;
  created_at: string;
  workspace_id: string;
  network_type: NetworkType;
  feeder_id: string;
  feeder_name: string;
  feeder_code: string | null;
  substation_id: string;
  substation_name: string;
  substation_code: string | null;
  asset_count: number;
  export_count: number;
  latest_job: {
    id: string;
    mode: string;
    status: string;
    progress_percent: number;
    current_stage: string | null;
    error_message: string | null;
    created_at: string;
  } | null;
}

export interface SurveyDetails {
  id: string;
  name: string;
  status: string;
  source_folder: string | null;
  input_type?: InputType;
  image_processing_mode?: ImageProcessingMode | null;
  recursive_scan?: boolean;
  created_at: string;
  workspace: { id: string; network_type: NetworkType };
  feeder: { id: string; name: string; code: string | null };
  substation: { id: string; name: string; code: string | null };
  sessions_count: number;
  asset_count: number;
  review_required_count: number;
  exports: ExportArtifact[];
  latest_job: ProcessingJob | null;
}

export interface DashboardSummary {
  counts: {
    substations: number;
    feeders: number;
    workspaces: number;
    ht_workspaces: number;
    lt_workspaces: number;
    survey_runs: number;
    active_jobs: number;
    completed_jobs: number;
    failed_or_blocked_jobs: number;
    identified_assets: number;
    review_required_assets: number;
  };
  system: {
    backend_status: "healthy" | "degraded";
    ffmpeg_available: boolean;
    ffprobe_available: boolean;
    inference_device: string;
    resolved_device: string;
    model_inference_ready: boolean;
    required_models_missing: string[];
  };
  recent_surveys: Array<{
    survey_id: string;
    survey_name: string;
    status: string;
    source_folder: string | null;
    created_at: string;
    substation_id: string;
    substation_name: string;
    feeder_id: string;
    feeder_name: string;
    workspace_id: string;
    network_type: NetworkType;
    latest_job_id: string | null;
    latest_job_status: string | null;
    latest_job_mode: string | null;
    latest_job_progress: number | null;
  }>;
}

export interface DirectoryBrowseResult {
  current_path: string;
  parent_path: string | null;
  video_files_in_dir: number;
  srt_files_in_dir: number;
  directories: Array<{ name: string; path: string }>;
  quick_roots: Array<{ label: string; path: string }>;
  restricted_roots: string[];
}

export interface VideoSrtPairItem {
  pair_id: number;
  filename: string;
  video_path: string;
  srt_path: string;
  video_size_mb: number;
  srt_size_kb: number;
  recording_timestamp: string | null;
  duration_seconds?: number | null;
  resolution?: string | null;
  fps?: string | null;
  frame_count?: number | null;
  codec_name?: string | null;
  srt_entry_count?: number | null;
  srt_status?: string | null;
}

export interface ScannedImageItem {
  image_index: number;
  filename: string;
  file_path: string;
  relative_directory: string;
  file_size_bytes: number;
  image_format: string;
  width: number;
  height: number;
  exif_orientation: number;
  capture_timestamp: string | null;
  has_valid_gps: boolean;
  latitude: number | null;
  longitude: number | null;
  coordinate_source: string;
  coordinate_status: string;
  gps_conflict: boolean;
  conflict_distance_meters?: number | null;
  extraction_methods: string[];
  is_exact_file_duplicate?: boolean;
  is_decoded_content_duplicate?: boolean;
  has_duplicate_filename?: boolean;
  dji_sequence_number?: number | null;
  has_dji_metadata?: boolean;
  telemetry?: {
    gimbal_pitch_degree?: number | null;
    gimbal_yaw_degree?: number | null;
    gimbal_roll_degree?: number | null;
    relative_altitude?: number | null;
    absolute_altitude?: number | null;
  };
  review_required: boolean;
  review_reasons: string[];
}

export interface InputValidationManifest {
  input_type?: InputType;
  image_processing_mode?: ImageProcessingMode;
  recursive_scan?: boolean;
  folder_path?: string;
  source_folder?: string;
  scanned_at?: string;
  status: "valid" | "requires_review" | "invalid" | "ready" | "blocked";
  summary: {
    total_videos?: number;
    total_srts?: number;
    matched_pairs?: number;
    missing_srt?: number;
    missing_video?: number;
    duplicate_groups?: number;
    ambiguous_matches?: number;
    empty_files?: number;
    unreadable_files?: number;
    unknown_timestamps?: number;
    ignored_files?: number;
    total_video_size_mb?: number;
    // Image scan summary fields
    total_images_found?: number;
    valid_images?: number;
    invalid_images?: number;
    images_with_gps?: number;
    images_without_gps?: number;
    images_with_dji_metadata?: number;
    top_view_pitch_candidates?: number;
    conflicting_metadata?: number;
    exact_duplicates?: number;
    decoded_content_duplicates?: number;
    duplicate_filenames?: number;
    possible_duplicate_groups?: number;
    corrupted_files?: number;
  };
  pairs?: VideoSrtPairItem[];
  images?: ScannedImageItem[];
  invalid_images?: Array<{ filename: string; file_path: string; status: string; reason: string }>;
  issues?: {
    missing_srt: string[];
    missing_video: string[];
    duplicates: Array<Record<string, unknown>>;
    ambiguous_matches?: Array<Record<string, unknown>>;
    empty_files: string[];
    unreadable_files?: string[];
    unknown_timestamps: string[];
  };
  ignored_files: string[];
}

export interface RecordingSessionInfo {
  session_id: string;
  session_index: number;
  start_time: string | null;
  end_time: string | null;
  total_duration_seconds: number;
  total_frames: number;
  stream_copy_compatible: boolean;
  compatibility_issues: string[];
  grouping_decisions: Array<Record<string, unknown>>;
  warnings: string[];
  clips: Array<{
    clip_index: number;
    pair_id: number;
    filename: string;
    video_path: string;
    srt_path: string;
    duration_seconds: number | null;
    frame_count: number | null;
    r_frame_rate: string | null;
    resolution: string | null;
    codec_name: string | null;
    start_timestamp: string | null;
    end_timestamp: string | null;
  }>;
  merge_report?: Record<string, unknown> | null;
  srt_merge_report?: Record<string, unknown> | null;
  sync_report?: {
    total_video_frames: number;
    total_srt_entries: number;
    matched_frames: number;
    exact_interval_matched_frames: number;
    tolerance_matched_frames: number;
    unmatched_frames: number;
    missing_coordinate_frames: number;
    interpolated_frames: number;
    mean_sync_error_ms: number | null;
    max_sync_error_ms: number | null;
    mean_start_delta_ms?: number | null;
    max_start_delta_ms?: number | null;
    mean_midpoint_delta_ms?: number | null;
    max_midpoint_delta_ms?: number | null;
    sync_error_definition?: string;
    timing_sources: Record<string, string>;
    clip_boundary_checks: Array<Record<string, unknown>>;
  } | null;
  merged_video_available?: boolean;
  merged_video_downloadable?: boolean;
  preview_video_available?: boolean;
}

export interface SessionManifestResponse {
  status: string;
  session_count: number;
  sessions: RecordingSessionInfo[];
  decisions: Array<Record<string, unknown>>;
  warnings: string[];
}

export interface StageResult {
  stage_name: string;
  stage_order: number;
  status: ProcessingStatus;
  progress_percent: number;
  started_at: string | null;
  completed_at: string | null;
  input_refs_json: string | null;
  output_refs_json: string | null;
  stats_json: string | null;
  warnings_json: string | null;
  error_details: string | null;
}

export interface ProcessingJob {
  id: string;
  survey_run_id: string;
  mode: string;
  status: ProcessingStatus;
  device: string;
  sample_interval: number;
  config_json?: string | null;
  current_stage: string | null;
  progress_percent: number;
  cancel_requested: boolean;
  error_message: string | null;
  started_at: string | null;
  completed_at: string | null;
  created_at: string;
  stages: StageResult[];
}

export interface ProcessSurveyPayload {
  mode?: "prepare_only" | "detect_only" | "full";
  prepare_only: boolean;
  device: string;
  sample_interval?: number;
  target_sampling_fps?: number | null;
  sampling_mode?: "fixed_fps" | "all_frames" | "adaptive_fps" | "legacy_interval";
  adaptive_boost_fps?: number | null;
  detection_runtime?: "auto" | "pytorch" | "onnxruntime" | "openvino";
  annotated_video_resolution?: "720p" | "1080p" | "source";
  annotated_video_mode?: "sampled_inference" | "tracked_overlay";
  annotated_video_timing_mode?: "source_duration" | "accelerated";
  annotated_video_segment_frames?: number | null;
  logical_merge_only: boolean;
  detection_confidence_threshold?: number;
  detection_strong_confidence_threshold?: number;
  detection_candidate_collection_threshold?: number;
  detection_filtering_mode?: "two_stage_collect" | "strict_inference";
  classification_confidence_threshold?: number;
  tracker_low_conf_threshold?: number;
  tracker_allow_low_confidence_new_tracks?: boolean;
  detection_image_size?: number | null;
  crop_padding?: number;
  max_duration_seconds?: number | null;
  max_frames?: number | null;
  live_preview_interval_ms?: number;
  session_max_temporal_gap_seconds?: number;
  session_max_spatial_gap_meters?: number;
  video_merge_fallback_strategy?: "fail" | "reencode";
  sync_tolerance_ms?: number;
  gps_neighbourhood_frames?: number;
  gps_cluster_radius_meters?: number;
  top_view_min_suitability_score?: number;
  tracker_max_age_frames?: number;
  tracker_iou_threshold?: number;
  tracklet_association_enabled?: boolean;
  asset_grouping_auto_merge_enabled?: boolean;
  candidate_verification_enabled?: boolean;
  accuracy_profile?: "baseline" | "balanced" | "experimental_accuracy_improvement";
  enable_optional_attributes?: boolean;
  image_enhancement_enabled?: boolean;
  image_enhancement_profile?: "disabled" | "fast" | "balanced" | "quality_priority";
  classification_input_policy?: "original_only" | "enhanced_if_accepted" | "benchmark_original_and_enhanced";
  classification_profile?: "baseline" | "fast" | "balanced" | "accuracy_priority";
  multi_observation_classification_enabled?: boolean;
  classification_max_observations?: number;
  classification_fusion_method?: "primary_only" | "uniform_average" | "quality_weighted" | "robust_consensus";
  input_type?: InputType;
  image_processing_mode?: ImageProcessingMode;
  recursive_scan?: boolean;
  image_gps_extraction_enabled?: boolean;
  image_duplicate_check_enabled?: boolean;
  image_verification_enabled?: boolean;
  image_detection_enabled?: boolean;
  image_batch_size?: number;
  image_detection_confidence_threshold?: number;
  dji_top_view_pitch_min?: number;
  dji_top_view_pitch_max?: number;
  dji_association_max_time_gap_seconds?: number | null;
  dji_association_max_spatial_gap_meters?: number | null;
  dji_session_gap_seconds?: number | null;
  dji_min_group_association_score?: number;
  dji_grouping_preview_only?: boolean;
}

export interface MultiViewPreviewResponse {
  survey_run_id: string;
  mode: string;
  summary: Record<string, number>;
  windows: Record<string, unknown>;
  groups: Array<{
    group_id: string;
    session_id: string;
    association_status: string;
    is_complete_triplet: boolean;
    missing_views: string[];
    full_view_filename: string | null;
    top_view_filename: string | null;
    front_view_filename: string | null;
    latitude: number | null;
    longitude: number | null;
    mean_association_score: number;
    review_required: boolean;
    review_reasons: string[];
  }>;
  unmatched_images: Array<Record<string, unknown>>;
}

export interface LiveInferenceStatus {
  survey_run_id: string;
  job_id: string | null;
  status: string;
  stage: string | null;
  device: string;
  progress_percent: number;
  current_source_video: string | null;
  current_frame_index: number | null;
  source_frame_index?: number | null;
  total_sampled_frames?: number | null;
  current_timestamp: string | null;
  status_message?: string | null;
  frames_processed: number;
  processing_fps: number;
  source_video_fps?: number | null;
  target_sampling_fps?: number | null;
  sampling_mode?: string | null;
  detection_runtime?: string | null;
  detection_image_size?: number | null;
  elapsed_seconds?: number;
  eta_seconds?: number | null;
  annotated_segments_count?: number;
  partial_video_available?: boolean;
  annotated_video_available?: boolean;
  merged_video_available?: boolean;
  merged_video_download_url?: string | null;
  merged_video_sessions?: Array<{
    session_id: string;
    available_on_disk: boolean;
    downloadable: boolean;
    file_size_bytes: number;
    download_url: string | null;
  }>;
  is_finalized?: boolean;
  model_statuses?: Record<string, ModelStatusSummaryItem>;
  classification_metrics?: TrackClassificationMetrics;
  category_color_legend?: CategoryColorLegendItem[];
  total_detections: number;
  active_tracks: number;
  estimated_assets: number;
  selected_crops: number;
  frame_seq: number;
  has_preview_frame: boolean;
  has_raw_preview_frame?: boolean;
  latest_detections: Array<{
    detection_id?: string;
    bounding_box?: number[];
    frame_width?: number;
    frame_height?: number;
    detection_confidence?: number;
    detected_class?: string;
    track_id?: number;
    asset_id?: string;
    predicted_class?: string | null;
    classification_confidence?: number | null;
    classification_status?: string;
    pole_material?: string | null;
    material_confidence?: number | null;
    material_status?: string;
    material_mapping_verified?: boolean;
    review_required?: boolean;
  }>;
  recent_crops: Array<{
    detection_id?: string;
    frame_index?: number;
    track_id?: number;
    asset_id?: string;
    confidence?: number;
    class_name?: string;
    predicted_class?: string | null;
    classification_confidence?: number | null;
    classification_status?: string;
    pole_material?: string | null;
    material_confidence?: number | null;
    material_status?: string;
    crop_path?: string;
  }>;
  updated_at?: number;
}

export interface CategoryColorLegendItem {
  key: string;
  label: string;
  color_name: string;
  hex: string;
}

export interface ModelStatusSummaryItem {
  status: string;
  readiness_state?: string;
  architecture?: string | null;
  model_version?: string | null;
  device?: string | null;
  classes?: string[];
  mapping_verified?: boolean;
}

export interface TrackClassificationMetrics {
  cached_tracks?: number;
  max_entries?: number;
  cache_hits?: number;
  cache_misses?: number;
  cache_reuse_ratio?: number;
  electrical_invocations?: number;
  material_invocations?: number;
  reclassifications?: number;
  electrical_failures?: number;
  material_failures?: number;
  total_classification_duration_s?: number;
}

export interface OverlayFrameDetection {
  bbox_out: number[];
  bbox_norm: number[];
  track_id: number | null;
  asset_id: string | null;
  detection_confidence: number | null;
  predicted_class: string | null;
  category_label: string;
  classification_confidence: number | null;
  classification_status: string;
  pole_material: string | null;
  material_label: string;
  material_confidence: number | null;
  material_status: string;
  material_mapping_verified: boolean;
  review_required: boolean;
  is_finalized: boolean;
  lines: string[];
}

export interface AnnotatedVideoOverlaysResponse {
  survey_run_id: string;
  is_finalized: boolean;
  width: number;
  height: number;
  encoder_fps: number;
  preserves_source_duration: boolean;
  duration_seconds: number;
  category_color_legend: CategoryColorLegendItem[];
  model_statuses: Record<string, ModelStatusSummaryItem>;
  frames: Array<{
    sampled_index: number;
    global_frame_index: number;
    source_frame_index: number;
    source_clip_index: number;
    playback_timestamp: string;
    pts_ms: number;
    video_start_seconds: number;
    video_end_seconds: number;
    is_interpolated_overlay: boolean;
    detections: OverlayFrameDetection[];
  }>;
}

export interface ModelStatusDetail {
  name: string;
  task: string;
  required: boolean;
  architecture: string;
  format: string;
  weights_path: string;
  weights_exists: boolean;
  runtime_available: boolean;
  architecture_ready: boolean;
  status: string;
  readiness_state?: string;
  model_version: string;
  details: string;
  file_size_bytes?: number;
  checkpoint_sha256?: string | null;
  inspected_metadata?: Record<string, unknown>;
  input_width?: number;
  input_height?: number;
  class_mapping?: Record<string, string>;
  confidence_threshold?: number;
  iou_threshold?: number;
  architecture_module?: string | null;
  supports_top_region?: boolean;
  requires_top_region?: boolean;
  mapping_verified?: boolean;
  preprocessing?: Record<string, unknown>;
}

export interface ModelAvailabilityResponse {
  config_path: string;
  config_valid: boolean;
  config_error: string | null;
  resolved_device: string;
  inference_ready: boolean;
  detect_only_ready?: boolean;
  required_missing: string[];
  models: Record<string, ModelStatusDetail>;
}

export interface PhysicalAssetSummary {
  id: string;
  survey_run_id: string;
  asset_code: string;
  association_status: string;
  predicted_class: PoleClass | string | null;
  detection_confidence: number | null;
  classification_confidence: number | null;
  latitude: number | null;
  longitude: number | null;
  coordinate_method: string | null;
  coordinate_status: CoordinateStatus | string;
  coordinate_quality_score: number | null;
  gps_dispersion_meters: number | null;
  pole_material: string | null;
  material_confidence?: number | null;
  source_type?: InputType | string;
  source_image_path?: string | null;
  source_image_filename?: string | null;
  capture_timestamp?: string | null;
  coordinate_source?: string | null;
  source_video?: string | null;
  source_srt?: string | null;
  top_view_image_path?: string | null;
  classification_image_path?: string | null;
  source_frame_index: number | null;
  global_frame_index: number | null;
  recording_timestamp: string | null;
  review_required: boolean;
  review_reason: string | null;
  detection_model_version: string | null;
  classification_model_version: string | null;
  created_at: string;
}

export interface PhysicalAssetDetail extends PhysicalAssetSummary {
  internal_asset_id?: string | null;
  candidate_full_pole_observations?: Array<{
    frame_index: number;
    source_frame_index?: number;
    source_video?: string;
    crop_path?: string | null;
    quality_score?: number;
    is_eligible?: boolean;
    sharpness_score?: number;
  }>;
  survey_context: {
    substation_name: string;
    feeder_name: string;
    network_type: NetworkType;
    survey_name: string;
  } | null;
  supporting_track_ids: number[];
  source_type?: string;
  source_image_path?: string | null;
  source_image_filename?: string | null;
  capture_timestamp?: string | null;
  coordinate_source?: string | null;
  coordinate_provenance?: Record<string, unknown> | null;
  source_video: string | null;
  source_srt: string | null;
  top_view_image_path: string | null;
  classification_image_path: string | null;
  selected_observations: Array<{
    view_type: string;
    frame_index: number;
    source_frame_index: number;
    timestamp_ms: number;
    playback_timestamp: string;
    source_video: string;
    bbox: number[];
    detection_confidence: number;
    suitability_score: number;
    selection_method: string;
    image_path: string | null;
    evidence: Record<string, unknown>;
    requires_review: boolean;
    review_reason: string | null;
  }>;
  geolocation_estimates: Array<{
    latitude: number | null;
    longitude: number | null;
    coordinate_method: string;
    coordinate_status: string;
    selected_frame_index: number;
    selected_telemetry_index: number | null;
    gps_neighbourhood_size: number;
    gps_repeat_count: number;
    gps_cluster_size: number;
    gps_dispersion_meters: number | null;
    top_view_suitability: number;
    coordinate_quality_score: number;
    review_required: boolean;
    review_reason: string | null;
    diagnostics: Record<string, unknown>;
  }>;
  classification_results: Array<{
    predicted_class: string | null;
    confidence: number | null;
    probabilities: Record<string, number>;
    model_name: string;
    model_version: string;
    used_top_region: boolean;
    observations_used: number;
    contextual_mismatch: boolean;
    review_required: boolean;
    review_reason: string | null;
  }>;
  attribute_predictions: Array<{
    attribute_name: string;
    predicted_value: string | null;
    confidence: number | null;
    model_name: string;
    model_version: string;
    availability_status: string;
    details: string | null;
  }>;
  reviews: Array<{
    id: string;
    reviewer: string;
    decision: string;
    reviewed_class: string | null;
    reviewed_latitude: number | null;
    reviewed_longitude: number | null;
    reviewed_material: string | null;
    notes: string | null;
    created_at: string;
  }>;
}

export interface GeolocationContextResponse {
  asset_id: string;
  asset_code: string;
  source_type?: string;
  source_image_filename?: string | null;
  capture_timestamp?: string | null;
  coordinate_source?: string | null;
  coordinate_provenance?: Record<string, unknown> | null;
  window: number;
  selected_latitude: number | null;
  selected_longitude: number | null;
  coordinate_status?: string;
  coordinate_method?: string;
  gps_dispersion_meters?: number | null;
  entries: Array<{
    relative_entry: number;
    telemetry_index: number;
    frame_index: number | null;
    recording_timestamp: string | null;
    latitude: number | null;
    longitude: number | null;
    relative_altitude: number | null;
    distance_from_selected_m: number | null;
    in_cluster: boolean;
    is_selected_center: boolean;
  }>;
}

export interface ExportArtifact {
  id: string;
  survey_run_id: string;
  format: string;
  file_path: string;
  file_size_bytes: number;
  record_count: number;
  created_at: string;
}

export interface FinalExportItem {
  key: string;
  label: string;
  group: string;
  filename: string;
  available: boolean;
  item_count: number | null;
  file_size_bytes: number;
  download_url: string | null;
}

export interface FinalExportsSummary {
  survey_run_id: string;
  generated: boolean;
  validation_report: {
    export_version?: number;
    export_policy?: string;
    export_status?: string;
    schema_version?: string;
    schema_status?: string;
    schema_column_count?: number;
    schema_common_column_count?: number;
    schema_lt_column_count?: number;
    schema_column_counts_by_category?: Record<string, number>;
    manual_rule_conflicts_count?: number;
    reference_files_inspected?: string[];
    missing_reference_files?: string[];
    total_physical_asset_candidates?: number;
    included_assets_count?: number;
    included_assets_still_requiring_review?: number;
    assets_pending_review_total?: number;
    excluded_assets_count?: number;
    excel_row_counts_by_category?: Record<string, number>;
    image_counts_by_category?: Record<string, number>;
    missing_image_source_count?: number;
    missing_image_refs_count?: number;
    duplicate_asset_references?: number;
    validation_passed?: boolean;
    validation_limitation?: string;
  } | null;
  items: FinalExportItem[];
}

export interface AnnotatedVideoSegmentInfo {
  segment_index: number;
  filename: string;
  file_path: string;
  sampled_frames: number;
  encoded_frames: number;
  duration_seconds: number;
  size_bytes: number;
  start_frame: number | null;
  end_frame: number | null;
  start_timestamp: string | null;
  end_timestamp: string | null;
  status: string;
}

export interface AnnotatedVideoStatusResponse {
  survey_run_id: string;
  final_available: boolean;
  final_metadata: {
    survey_run_id?: string;
    status?: string;
    file_path?: string;
    file_size_bytes?: number;
    duration_seconds?: number;
    encoded_frame_count?: number;
    sampled_frame_count?: number;
    codec_name?: string;
    pixel_format?: string;
    resolution?: string;
    resolution_preset?: string;
    output_mode?: string;
    sampling_mode?: string;
    sampling_label?: string;
    effective_sampling_fps?: number;
    encoder_fps?: number;
    preserves_source_duration?: boolean;
    model_label?: string;
    segments_count?: number;
    encoding_overhead_seconds?: number;
    note?: string;
  } | null;
  partial_available: boolean;
  segments_manifest: {
    status?: string;
    output_mode?: string;
    sampling_mode?: string;
    sampling_label?: string;
    effective_sampling_fps?: number;
    preserves_source_duration?: boolean;
    resolution?: string;
    model_label?: string;
    total_frames_written?: number;
    finalized_segments_count?: number;
    total_duration_seconds?: number;
    partial_video_available?: boolean;
    final_video_available?: boolean;
    segments?: AnnotatedVideoSegmentInfo[];
  } | null;
  is_finalized?: boolean;
  model_statuses?: Record<string, ModelStatusSummaryItem>;
  category_color_legend?: CategoryColorLegendItem[];
  performance_metrics?: Record<string, unknown>;
  overlays_available?: boolean;
  overlays_url?: string | null;
  reconstruction_readiness: {
    can_reconstruct: boolean;
    mode: string;
    reason: string;
    detections_count: number;
    evidence_frames_count: number;
  };
  stream_url: string | null;
  partial_stream_url: string | null;
  download_url: string | null;
  partial_download_url: string | null;
  merged_video_available?: boolean;
  merged_video_download_url?: string | null;
  merged_video_sessions?: Array<{
    session_id: string;
    available_on_disk: boolean;
    downloadable: boolean;
    file_size_bytes: number;
    download_url: string | null;
  }>;
}

export interface SamplingEstimateResponse {
  survey_run_id: string;
  source: string;
  total_source_frames: number;
  total_duration_seconds: number;
  source_video_fps: number;
  estimated_sampled_frames: number;
}

export interface SystemSettingsResponse {
  read_only: Record<string, unknown>;
  runtime_configurable: {
    inference_device: string;
    frame_sample_interval: number;
    default_target_sampling_fps?: number;
    default_sampling_mode?: "fixed_fps" | "all_frames" | "adaptive_fps" | "legacy_interval";
    default_detection_runtime?: "auto" | "pytorch" | "onnxruntime" | "openvino";
    cpu_inference_threads?: number | null;
    annotated_video_resolution?: "720p" | "1080p" | "source";
    annotated_video_timing_mode?: "source_duration" | "accelerated";
    logical_merge_only: boolean;
    video_merge_fallback_strategy: "fail" | "reencode";
    session_max_temporal_gap_seconds: number;
    session_max_spatial_gap_meters: number;
    sync_tolerance_ms: number;
    detection_confidence_threshold: number;
    detection_strong_confidence_threshold?: number;
    detection_candidate_collection_threshold?: number;
    detection_filtering_mode?: "two_stage_collect" | "strict_inference";
    tracker_existing_track_support_threshold?: number;
    tracker_allow_low_confidence_new_tracks?: boolean;
    accuracy_profile?: "baseline" | "balanced" | "experimental_accuracy_improvement";
    tracker_suppress_same_frame_duplicates?: boolean;
    tracklet_association_enabled?: boolean;
    asset_grouping_auto_merge_enabled?: boolean;
    classification_min_confidence: number;
    gps_neighbourhood_frames: number;
    gps_cluster_radius_meters: number;
    top_view_min_suitability_score: number;
    excel_thumbnail_width: number;
    excel_thumbnail_height: number;
    excel_embed_thumbnails: boolean;
    enable_optional_attributes: boolean;
  };
}

export interface SystemDiagnostics {
  backend_connectivity: boolean;
  database_connected: boolean;
  alembic_revision: string | null;
  ffmpeg_available: boolean;
  ffprobe_available: boolean;
  raw_data_dir_accessible: boolean;
  output_dir_accessible: boolean;
  disk_free_gb: number;
  disk_total_gb: number;
  worker_max_threads: number;
  inference_device: string;
  resolved_device: string;
  cuda_available: boolean;
  ml_runtimes: Record<string, boolean>;
  models: ModelAvailabilityResponse;
}
