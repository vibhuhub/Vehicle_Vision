import {
  useMemo,
  useState,
} from "react";

import { useQuery } from "@tanstack/react-query";

import {
  api,
  arrayOf,
  boolOf,
  errorMessage,
  numberOf,
  percentage,
  stringOf,
} from "../api/client";

import {
  Badge,
  Card,
  ErrorPanel,
  Loading,
  PageHeader,
} from "../components/UI";

import { DataTable } from "../components/DataTable";

import type { Vehicle } from "../types";


const REFRESH_INTERVAL_MS = 2_000;


function normalizedText(value: unknown): string {
  return stringOf(value, "")
    .trim()
    .replaceAll("_", " ")
    .toUpperCase();
}


function vehicleStatus(vehicle: Vehicle): string {
  if (boolOf(vehicle.inside)) {
    return "INSIDE";
  }

  const status = normalizedText(
    vehicle.current_status,
  );

  return status || "OUTSIDE";
}


function vehicleType(vehicle: Vehicle): string {
  return normalizedText(
    vehicle.vehicle_type ??
      vehicle.latest_vehicle_type,
  ) || "—";
}


function plateColor(vehicle: Vehicle): string {
  return normalizedText(
    vehicle.plate_color,
  ) || "UNKNOWN";
}


function powerType(vehicle: Vehicle): string {
  return normalizedText(
    vehicle.power_type,
  ) || "UNKNOWN";
}


function recognitionConfidence(
  vehicle: Vehicle,
): string {
  return percentage(
    vehicle.recognition_confidence ??
      vehicle.consensus_confidence ??
      vehicle.ocr_confidence ??
      vehicle.best_ocr_confidence,
  );
}


function formatVideoTime(
  value: unknown,
): string {
  const seconds = numberOf(
    value,
    Number.NaN,
  );

  if (
    !Number.isFinite(seconds) ||
    seconds < 0
  ) {
    return "—";
  }

  const totalSeconds = Math.floor(seconds);
  const hours = Math.floor(
    totalSeconds / 3600,
  );
  const minutes = Math.floor(
    (totalSeconds % 3600) / 60,
  );
  const remainingSeconds =
    totalSeconds % 60;

  if (hours > 0) {
    return [
      hours,
      minutes,
      remainingSeconds,
    ]
      .map((part) =>
        String(part).padStart(2, "0"),
      )
      .join(":");
  }

  return [
    minutes,
    remainingSeconds,
  ]
    .map((part) =>
      String(part).padStart(2, "0"),
    )
    .join(":");
}


function sortTimestamp(vehicle: Vehicle): number {
  return numberOf(
    vehicle.last_seen_seconds ??
      vehicle.last_seen_at,
    0,
  );
}


export function VehiclesPage() {
  const [search, setSearch] = useState("");
  const [statusFilter, setStatusFilter] =
    useState("ALL");

  const vehiclesQuery = useQuery({
    queryKey: ["vehicles"],
    queryFn: async () =>
      (
        await api.get("/api/vehicles", {
          params: {
            limit: 1000,
            offset: 0,
          },
        })
      ).data,
    refetchInterval: REFRESH_INTERVAL_MS,
    placeholderData: (previousData) =>
      previousData,
  });

  const allVehicles = useMemo(
    () =>
      arrayOf<Vehicle>(
        vehiclesQuery.data,
        "vehicles",
        "items",
      ),
    [vehiclesQuery.data],
  );

  const rows = useMemo(() => {
    const query = search
      .trim()
      .toLowerCase();

    return [...allVehicles]
      .filter((vehicle) => {
        const status =
          vehicleStatus(vehicle);

        if (
          statusFilter !== "ALL" &&
          status !== statusFilter
        ) {
          return false;
        }

        if (!query) {
          return true;
        }

        const searchable = [
          vehicle.plate,
          vehicleType(vehicle),
          plateColor(vehicle),
          powerType(vehicle),
          status,
          vehicle.vehicle_id,
        ]
          .map((value) =>
            stringOf(value, "")
              .toLowerCase(),
          )
          .join(" ");

        return searchable.includes(query);
      })
      .sort(
        (left, right) =>
          sortTimestamp(right) -
          sortTimestamp(left),
      );
  }, [
    allVehicles,
    search,
    statusFilter,
  ]);

  const insideCount = useMemo(
    () =>
      allVehicles.filter(
        (vehicle) =>
          vehicleStatus(vehicle) ===
          "INSIDE",
      ).length,
    [allVehicles],
  );

  if (
    vehiclesQuery.isPending &&
    !vehiclesQuery.data
  ) {
    return (
      <Loading text="Loading vehicles..." />
    );
  }

  if (
    vehiclesQuery.error &&
    !vehiclesQuery.data
  ) {
    return (
      <ErrorPanel
        message={errorMessage(
          vehiclesQuery.error,
        )}
      />
    );
  }

  return (
    <>
      <PageHeader
        title="Vehicles"
        subtitle="Known vehicles, occupancy and recognition details"
      />

      {vehiclesQuery.error && (
        <ErrorPanel
          message={`Refresh warning: ${errorMessage(
            vehiclesQuery.error,
          )}`}
        />
      )}

      <Card>
        <div className="filter-bar">
          <input
            aria-label="Search vehicles"
            placeholder="Search plate, vehicle, colour or power type..."
            value={search}
            onChange={(event) =>
              setSearch(
                event.target.value,
              )
            }
          />

          <select
            aria-label="Filter by vehicle status"
            value={statusFilter}
            onChange={(event) =>
              setStatusFilter(
                event.target.value,
              )
            }
          >
            <option value="ALL">
              All statuses
            </option>
            <option value="INSIDE">
              Inside
            </option>
            <option value="OUTSIDE">
              Outside
            </option>
          </select>

          <span>
            {rows.length} records ·{" "}
            {insideCount} inside
          </span>
        </div>

        <DataTable
          rows={rows}
          keyOf={(row) =>
            row.vehicle_id
          }
          columns={[
            {
              key: "id",
              header: "ID",
              render: (row) =>
                row.vehicle_id,
            },
            {
              key: "plate",
              header: "Registration",
              render: (row) => (
                <strong>
                  {stringOf(
                    row.plate,
                  )}
                </strong>
              ),
            },
            {
              key: "type",
              header: "Vehicle",
              render: vehicleType,
            },
            {
              key: "plate-color",
              header: "Plate colour",
              render: (row) => (
                <Badge
                  value={plateColor(row)}
                />
              ),
            },
            {
              key: "power",
              header: "Power type",
              render: (row) => (
                <Badge
                  value={powerType(row)}
                />
              ),
            },
            {
              key: "status",
              header: "Status",
              render: (row) => (
                <Badge
                  value={vehicleStatus(row)}
                />
              ),
            },
            {
              key: "confidence",
              header: "Recognition",
              render:
                recognitionConfidence,
            },
            {
              key: "appearances",
              header: "Appearances",
              render: (row) =>
                numberOf(
                  row.appearance_count,
                ),
            },
            {
              key: "visits",
              header: "Visits",
              render: (row) =>
                numberOf(
                  row.visit_count,
                ),
            },
            {
              key: "last-in",
              header: "Last IN",
              render: (row) =>
                formatVideoTime(
                  row.last_in_time,
                ),
            },
            {
              key: "last-out",
              header: "Last OUT",
              render: (row) =>
                formatVideoTime(
                  row.last_out_time,
                ),
            },
            {
              key: "last-seen",
              header: "Last seen",
              render: (row) =>
                formatVideoTime(
                  row.last_seen_seconds,
                ),
            },
          ]}
        />
      </Card>
    </>
  );
}
