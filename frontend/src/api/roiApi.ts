import { api } from "./client";

export type ROIKind =
  | "DETECTION_ZONE"
  | "OCR_ZONE"
  | "ENTRY_ZONE"
  | "EXIT_ZONE"
  | "RESTRICTED_ZONE";

export interface ROIPoint {
  x: number;
  y: number;
}

export interface ROIZone {
  id: string;
  name: string;
  kind: ROIKind;
  enabled: boolean;
  color: string;
  opacity: number;
  line_width: number;
  points: ROIPoint[];
}

export interface ROIConfig {
  version: number;
  configured: boolean;
  source_width: number;
  source_height: number;
  use_roi_mask: boolean;
  draw_roi: boolean;
  draw_roi_overlay: boolean;
  active_zone_id: string;
  zones: ROIZone[];
}

interface ROIResponse {
  success: boolean;
  configured?: boolean;
  config?: ROIConfig | null;
  message?: string;
}

export async function getROI(): Promise<ROIConfig | null> {
  const response = await api.get<ROIResponse>("/api/roi/current");
  return response.data.config ?? null;
}

export async function saveROI(config: ROIConfig): Promise<ROIConfig> {
  const response = await api.put<ROIResponse>("/api/roi/current", config);
  return response.data.config ?? config;
}

export async function deleteROI(): Promise<void> {
  await api.delete("/api/roi/current");
}

export async function createDefaultROI(): Promise<ROIConfig> {
  const response = await api.post<ROIResponse>("/api/roi/default");
  if (!response.data.config) {
    throw new Error("Backend did not return the default ROI.");
  }
  return response.data.config;
}

export async function reloadProcessingROI(): Promise<void> {
  try {
    await api.post("/api/roi/reload-processing");
  } catch {
    await api.post("/api/processing/reload-roi");
  }
}
