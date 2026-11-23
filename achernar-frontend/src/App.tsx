import { lazy, Suspense } from "react";
import { Navigate, Outlet, Route, Routes } from "react-router-dom";
import TopNav from "./components/TopNav";
import Dashboard from "./pages/Dashboard";
import RunRoom from "./pages/RunRoom";

const CocLabelingPage = lazy(() => import("./features/coc-labeling/CocLabelingPage"));
const LabPage = lazy(() => import("./app/lab/LabPage"));

// The component lab is dev-only; a build includes it with VITE_ENABLE_LAB=true
// (used by the M2 acceptance checks).
const labEnabled = import.meta.env.DEV || import.meta.env.VITE_ENABLE_LAB === "true";

export default function App() {
  return (
    <Routes>
      {/* Redesigned pages render outside the legacy console (redesign plan 8.4). */}
      <Route path="/label/coc" element={<Suspense fallback={null}><CocLabelingPage /></Suspense>} />
      {labEnabled && <Route path="/__lab" element={<Suspense fallback={null}><LabPage /></Suspense>} />}

      <Route element={<LegacyConsole />}>
        <Route path="/" element={<Navigate to="/dashboard" replace />} />
        <Route path="/dashboard" element={<Dashboard />} />
        <Route path="/run" element={<RunRoom />} />
        <Route path="/equipment" element={<Navigate to="/dashboard" replace />} />
        <Route path="*" element={<Navigate to="/dashboard" replace />} />
      </Route>
    </Routes>
  );
}

/** The pre-redesign console. Its body-level styles live on .legacy-root (plan 8.4). */
function LegacyConsole() {
  return (
    <div className="legacy-root">
      <div className="app-root">
        <header className="top-nav-wrapper">
          <TopNav />
        </header>
        <Outlet />
      </div>
    </div>
  );
}
