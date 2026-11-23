import { Navigate, Route, Routes } from "react-router-dom";
import TopNav from "./components/TopNav";
import Dashboard from "./pages/Dashboard";
import RunRoom from "./pages/RunRoom";

export default function App() {
  // Every current route is the legacy console. Its body-level styles now live on
  // .legacy-root (redesign plan 8.4); the new workspaces will render outside it.
  return (
    <div className="legacy-root">
      <div className="app-root">
        <header className="top-nav-wrapper">
          <TopNav />
        </header>

        <Routes>
          <Route path="/" element={<Navigate to="/dashboard" replace />} />
          <Route path="/dashboard" element={<Dashboard />} />
          <Route path="/run" element={<RunRoom />} />
          <Route path="/equipment" element={<Navigate to="/dashboard" replace />} />
          <Route path="*" element={<Navigate to="/dashboard" replace />} />
        </Routes>
      </div>
    </div>
  );
}
