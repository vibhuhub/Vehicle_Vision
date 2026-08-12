export type Role = "ADMIN" | "OPERATOR" | "VIEWER";

export interface User {
  user_id: number;
  username: string;
  display_name?: string | null;
  role: Role;
  is_active: boolean;
  created_at?: number;
  updated_at?: number;
  last_login_at?: number | null;
}

export interface AuthResponse {
  token_type: string;
  access_token: string;
  refresh_token: string;
  access_expires_at: number;
  refresh_expires_at: number;
  user: User;
}

export interface Vehicle {
  vehicle_id: number;
  plate?: string | null;
  vehicle_type?: string | null;
  current_status?: string | null;
  inside?: boolean;
  appearance_count?: number;
  visit_count?: number;
  completed_visit_count?: number;
  first_seen_seconds?: number | null;
  last_seen_seconds?: number | null;
  last_in_time?: number | null;
  last_out_time?: number | null;
  first_seen_at?: number | null;
  last_seen_at?: number | null;

  plate_color?: string | null;
  plate_color_confidence?: number | null;
  power_type?: string | null;
  ev_confidence?: number | null;
  recognition_confidence?: number | null;
  valid_plate?: boolean;

  [key: string]: unknown;
}

export interface GateEvent {
  event_id: number;
  vehicle_id?: number;
  plate?: string | null;
  event_type?: string;
  vehicle_type?: string | null;
  track_id?: number | null;
  source_timestamp?: number | null;
  event_time_text?: string | null;
  created_at?: number | null;
  frame_id?: number | null;

  plate_color?: string | null;
  plate_color_confidence?: number | null;
  power_type?: string | null;
  ev_confidence?: number | null;
  confidence?: number | null;
  valid_plate?: boolean;

  frame_path?: string | null;
  vehicle_crop_path?: string | null;
  plate_crop_path?: string | null;

  [key: string]: unknown;
}

export interface LatestRecognition {
  plate?: string | null;
  vehicle_id?: number | null;
  vehicle_type?: string | null;
  track_id?: number | null;
  vehicle_status?: string | null;
  appearance_count?: number;

  vehicle_confidence?: number | null;
  plate_confidence?: number | null;
  ocr_confidence?: number | null;
  combined_ocr_confidence?: number | null;

  plate_color?: string | null;
  plate_color_confidence?: number | null;
  power_type?: string | null;
  ev_confidence?: number | null;

  consensus_text?: string | null;
  consensus_votes?: number;
  consensus_confidence?: number;
  valid_plate?: boolean;
  recognition_complete?: boolean;

  gate_event_type?: string | null;
  gate_event_time?: number | null;
  gate_event_time_text?: string | null;
  in_time?: number | null;
  out_time?: number | null;

  frame_id?: number | null;
  source_timestamp?: number | null;
  timestamp?: number | null;

  [key: string]: unknown;
}

export interface UploadItem {
  filename: string;
  original_filename?: string;
  size_mb?: number;
  width?: number;
  height?: number;
  fps?: number;
  duration_seconds?: number;

  [key: string]: unknown;
}

export interface Evidence {
  evidence_id: number;
  event_id?: number;
  vehicle_id?: number;
  plate?: string;
  evidence_type?: string;
  filename?: string;
  size_bytes?: number;

  [key: string]: unknown;
}

export type JsonRecord = Record<string, unknown>;
