import { useMemo } from "react";
import { useQuery } from "@tanstack/react-query";

import {
  api,
  arrayOf,
  errorMessage,
  rec,
} from "../api/client";

import {
  Badge,
  Card,
  ErrorPanel,
  Loading,
  PageHeader,
  StatCard,
} from "../components/UI";

import { DataTable } from "../components/DataTable";
import { VideoPanel } from "../components/VideoPanel";

import type { GateEvent } from "../types";

const REFRESH_INTERVAL_MS = 2_000;

type UnknownRecord = Record<string, unknown>;

function firstValue(
  object: UnknownRecord,
  ...keys: string[]
): unknown {
  for (const key of keys) {
    const value = object[key];

    if (
      value !== undefined &&
      value !== null &&
      value !== ""
    ) {
      return value;
    }
  }

  return undefined;
}

function asString(
  value: unknown,
  fallback = "—",
): string {
  if (
    value === undefined ||
    value === null ||
    value === ""
  ) {
    return fallback;
  }

  return String(value);
}

function asNumber(
  value: unknown,
  fallback = 0,
): number {
  if (typeof value === "number") {
    return Number.isFinite(value)
      ? value
      : fallback;
  }

  if (typeof value === "string" && value.trim()) {
    const parsed = Number(value);

    return Number.isFinite(parsed)
      ? parsed
      : fallback;
  }

  return fallback;
}

function asBoolean(value: unknown): boolean {
  if (typeof value === "boolean") {
    return value;
  }

  if (typeof value === "number") {
    return value !== 0;
  }

  if (typeof value === "string") {
    return ["true", "1", "yes"].includes(
      value.trim().toLowerCase(),
    );
  }

  return false;
}

function formatConfidence(value: unknown): string {
  const numeric = asNumber(value, Number.NaN);

  if (!Number.isFinite(numeric) || numeric <= 0) {
    return "—";
  }

  const percentage = numeric <= 1
    ? numeric * 100
    : numeric;

  return `${percentage.toFixed(1)}%`;
}

function formatFps(value: unknown): string {
  return `${asNumber(value).toFixed(1)} FPS`;
}

function normaliseLabel(
  value: unknown,
  fallback = "UNKNOWN",
): string {
  const text = asString(value, fallback)
    .trim()
    .replaceAll("_", " ")
    .toUpperCase();

  return text || fallback;
}

function getLatestResult(data: unknown): UnknownRecord {
  const root = rec(data);

  return rec(
    root.latest_result ??
      root.recognition_result ??
      rec(root.latest).latest_result ??
      root.latest,
  );
}

function getFinalPlate(
  latestData: unknown,
  latestResult: UnknownRecord,
): string {
  const validPlate = asBoolean(
    latestResult.valid_plate,
  );

  if (!validPlate) {
    return "—";
  }

  return asString(
    firstValue(
      latestResult,
      "consensus_text",
      "recognized_text",
      "plate",
    ) ??
      firstValue(
        rec(latestData),
        "latest_plate",
        "plate",
      ),
  );
}

function recognitionStatus(
  latestResult: UnknownRecord,
): string {
  if (
    asBoolean(latestResult.valid_plate) &&
    (
      asBoolean(latestResult.recognition_complete) ||
      latestResult.recognition_complete === undefined
    )
  ) {
    return "FINAL";
  }

  if (asBoolean(latestResult.plate_detected)) {
    return "READING";
  }

  if (
    asNumber(latestResult.track_id, -1) >= 0 ||
    asNumber(latestResult.vehicle_id, -1) >= 0
  ) {
    return "SEARCHING";
  }

  return "WAITING";
}

function eventTime(row: GateEvent): string {
  if (row.event_time_text) {
    return row.event_time_text;
  }

  if (
    row.source_timestamp !== undefined &&
    row.source_timestamp !== null
  ) {
    const totalSeconds = Math.max(
      0,
      Math.floor(Number(row.source_timestamp)),
    );
    const hours = Math.floor(totalSeconds / 3600);
    const minutes = Math.floor(
      (totalSeconds % 3600) / 60,
    );
    const seconds = totalSeconds % 60;

    return hours > 0
      ? `${String(hours).padStart(2, "0")}:${String(
          minutes,
        ).padStart(2, "0")}:${String(seconds).padStart(
          2,
          "0",
        )}`
      : `${String(minutes).padStart(2, "0")}:${String(
          seconds,
        ).padStart(2, "0")}`;
  }

  return "—";
}

export function DashboardPage() {
  const stats = useQuery({
    queryKey: ["statistics", "overview"],
    queryFn: async () =>
      (await api.get("/api/statistics/overview")).data,
    refetchInterval: REFRESH_INTERVAL_MS,
    placeholderData: (previousData) => previousData,
  });

  const latest = useQuery({
    queryKey: ["statistics", "latest"],
    queryFn: async () =>
      (await api.get("/api/statistics/latest")).data,
    refetchInterval: REFRESH_INTERVAL_MS,
    placeholderData: (previousData) => previousData,
  });

  const events = useQuery({
    queryKey: ["events", "recent"],
    queryFn: async () =>
      (
        await api.get("/api/events", {
          params: {
            limit: 8,
            offset: 0,
            newest_first: true,
          },
        })
      ).data,
    refetchInterval: REFRESH_INTERVAL_MS,
    placeholderData: (previousData) => previousData,
  });

  const statistics = useMemo(
    () => rec(rec(stats.data).overview ?? stats.data),
    [stats.data],
  );

  const latestRoot = useMemo(
    () => rec(latest.data),
    [latest.data],
  );

  const latestResult = useMemo(
    () => getLatestResult(latest.data),
    [latest.data],
  );

  const rows = useMemo(
    () =>
      arrayOf<GateEvent>(
        events.data,
        "events",
        "items",
      ).slice(0, 8),
    [events.data],
  );

  if (stats.isPending && !stats.data) {
    return <Loading text="Loading dashboard..." />;
  }

  if (stats.error && !stats.data) {
    return (
      <ErrorPanel
        message={errorMessage(stats.error)}
      />
    );
  }

  const finalPlate = getFinalPlate(
    latestRoot,
    latestResult,
  );

  const vehicleType = normaliseLabel(
    firstValue(
      latestResult,
      "vehicle_type",
      "latest_vehicle_type",
    ),
    "—",
  );

  const plateColor = normaliseLabel(
    firstValue(
      latestResult,
      "plate_color",
      "registration_color",
    ),
  );

  const powerType = normaliseLabel(
    firstValue(
      latestResult,
      "power_type",
      "vehicle_power_type",
    ),
  );

  const confidence = formatConfidence(
    firstValue(
      latestResult,
      "combined_ocr_confidence",
      "consensus_confidence",
      "ocr_confidence",
      "plate_confidence",
    ),
  );

  const status = recognitionStatus(latestResult);

  const queryError =
    (latest.error && !latest.data
      ? `Latest recognition: ${errorMessage(
          latest.error,
        )}`
      : null) ??
    (events.error && !events.data
      ? `Recent events: ${errorMessage(events.error)}`
      : null);

  return (
    <>
      <PageHeader
        title="Dashboard"
        subtitle="Real-time vehicle recognition and gate activity"
      />

      {queryError && (
        <ErrorPanel message={queryError} />
      )}

      <div className="stats-grid">
        <StatCard
          label="Vehicles inside"
          value={String(
            asNumber(
              firstValue(
                statistics,
                "vehicles_inside",
                "current_vehicle_count",
                "current_vehicles",
              ),
            ),
          )}
          tone="success"
        />

        <StatCard
          label="Total IN"
          value={String(
            asNumber(
              firstValue(
                statistics,
                "total_in_events",
                "total_in",
              ),
            ),
          )}
        />

        <StatCard
          label="Total OUT"
          value={String(
            asNumber(
              firstValue(
                statistics,
                "total_out_events",
                "total_out",
              ),
            ),
          )}
        />

        <StatCard
          label="Processing FPS"
          value={formatFps(
            firstValue(
              statistics,
              "processing_fps",
              "fps",
            ),
          )}
        />
      </div>

      <div className="dashboard-grid">
        <VideoPanel />

        <Card title="Latest recognition">
          <div className="recognition-panel">
            <div className="plate">
              {finalPlate}
            </div>

            <div>
              <span>Vehicle type</span>
              <strong>{vehicleType}</strong>
            </div>

            <div>
              <span>Plate colour</span>
              <Badge value={plateColor} />
            </div>

            <div>
              <span>Power type</span>
              <Badge value={powerType} />
            </div>

            <div>
              <span>Recognition</span>
              <strong>{confidence}</strong>
            </div>

            <div>
              <span>Status</span>
              <Badge value={status} />
            </div>
          </div>
        </Card>
      </div>

      <Card title="Recent gate events">
        <DataTable
          rows={rows}
          keyOf={(row) => row.event_id}
          columns={[
            {
              key: "plate",
              header: "Plate",
              render: (row) => row.plate ?? "—",
            },
            {
              key: "direction",
              header: "Direction",
              render: (row) => (
                <Badge
                  value={row.event_type ?? "UNKNOWN"}
                />
              ),
            },
            {
              key: "vehicle",
              header: "Vehicle",
              render: (row) =>
                normaliseLabel(
                  row.vehicle_type,
                  "—",
                ),
            },
            {
              key: "color",
              header: "Plate colour",
              render: (row) =>
                normaliseLabel(
                  row.plate_color,
                ),
            },
            {
              key: "power",
              header: "Power type",
              render: (row) =>
                normaliseLabel(
                  row.power_type,
                ),
            },
            {
              key: "time",
              header: "Time",
              render: eventTime,
            },
          ]}
        />
      </Card>
    </>
  );
}
