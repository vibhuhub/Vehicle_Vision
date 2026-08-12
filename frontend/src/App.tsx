import {
  Route,
  Routes,
} from "react-router-dom";

import {
  AppLayout,
} from "./layouts/AppLayout";

import {
  AnalyticsPage,
} from "./pages/AnalyticsPage";

import {
  DashboardPage,
} from "./pages/DashboardPage";

import {
  EventsPage,
} from "./pages/EventsPage";

import {
  EvidencePage,
} from "./pages/EvidencePage";

import {
  LogsPage,
} from "./pages/LogsPage";

import {
  MonitorPage,
} from "./pages/MonitorPage";

import {
  NotFoundPage,
} from "./pages/NotFoundPage";

import {
  ROIPage,
} from "./pages/ROIPage";

import {
  SettingsPage,
} from "./pages/SettingsPage";

import {
  SourcesPage,
} from "./pages/SourcesPage";

import {
  UsersPage,
} from "./pages/UsersPage";

import {
  VehiclesPage,
} from "./pages/VehiclesPage";


export default function App() {
  return (
    <Routes>
      <Route element={<AppLayout />}>
        <Route
          index
          element={<DashboardPage />}
        />

        <Route
          path="monitor"
          element={<MonitorPage />}
        />

        <Route
          path="sources"
          element={<SourcesPage />}
        />

        <Route
          path="roi"
          element={<ROIPage />}
        />

        <Route
          path="vehicles"
          element={<VehiclesPage />}
        />

        <Route
          path="events"
          element={<EventsPage />}
        />

        <Route
          path="evidence"
          element={<EvidencePage />}
        />

        <Route
          path="analytics"
          element={<AnalyticsPage />}
        />

        <Route
          path="settings"
          element={<SettingsPage />}
        />

        <Route
          path="logs"
          element={<LogsPage />}
        />

        <Route
          path="users"
          element={<UsersPage />}
        />
      </Route>

      <Route
        path="*"
        element={<NotFoundPage />}
      />
    </Routes>
  );
}
