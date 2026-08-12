import {
  Activity,
  BarChart3,
  Camera,
  Car,
  FileImage,
  Gauge,
  Menu,
  Pentagon,
  ScrollText,
  Settings,
  Shield,
  Upload,
  Users,
  X,
} from "lucide-react";

import {
  useState,
} from "react";

import {
  NavLink,
  Outlet,
} from "react-router-dom";

import {
  useWebSocket,
} from "../hooks/useWebSocket";


const navigationItems = [
  ["/", "Dashboard", Gauge],
  ["/monitor", "Live Monitor", Camera],
  ["/sources", "Sources", Upload],
  ["/roi", "ROI Editor", Pentagon],
  ["/vehicles", "Vehicles", Car],
  ["/events", "Events", Activity],
  ["/evidence", "Evidence", FileImage],
  ["/analytics", "Analytics", BarChart3],
  ["/settings", "Settings", Settings],
  ["/logs", "Logs", ScrollText],
  ["/users", "Users", Users],
] as const;


export function AppLayout() {
  const [open, setOpen] = useState(true);

  const {
    connected,
  } = useWebSocket();

  return (
    <div
      className={`app-shell ${
        open
          ? "sidebar-open"
          : "sidebar-closed"
      }`}
    >
      <aside className="sidebar">
        <div className="brand">
          <Shield size={22} />

          <span>
            VehicleVision
          </span>

          <button
            type="button"
            onClick={() => setOpen(false)}
          >
            <X size={18} />
          </button>
        </div>

        <nav>
          {navigationItems.map(
            ([path, label, Icon]) => (
              <NavLink
                key={path}
                to={path}
                end={path === "/"}
              >
                <Icon size={18} />
                <span>{label}</span>
              </NavLink>
            ),
          )}
        </nav>
      </aside>

      <div className="main-area">
        <header className="topbar">
          <button
            type="button"
            className="icon-btn"
            onClick={() => setOpen((value) => !value)}
          >
            <Menu size={20} />
          </button>

          <div className="topbar-right">
            <span
              className={`connection ${
                connected
                  ? "online"
                  : "offline"
              }`}
            >
              {connected
                ? "Live connected"
                : "Reconnecting"}
            </span>
          </div>
        </header>

        <main className="content">
          <Outlet />
        </main>
      </div>
    </div>
  );
}
