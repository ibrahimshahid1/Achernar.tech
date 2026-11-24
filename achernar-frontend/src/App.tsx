import { lazy, Suspense } from "react";
import { useRoutes } from "react-router-dom";
import { SHELL_ROUTES } from "./app/routes";

const CocLabelingPage = lazy(() => import("./features/coc-labeling/CocLabelingPage"));
const LabPage = lazy(() => import("./app/lab/LabPage"));

// The component lab is dev-only; a build includes it with VITE_ENABLE_LAB=true
// (used by the M2 acceptance checks).
const labEnabled = import.meta.env.DEV || import.meta.env.VITE_ENABLE_LAB === "true";

export default function App() {
  return useRoutes([
    // Pages outside the shell (redesign plan 8.4).
    { path: "/label/coc", element: <Suspense fallback={null}><CocLabelingPage /></Suspense> },
    ...(labEnabled ? [{ path: "/__lab", element: <Suspense fallback={null}><LabPage /></Suspense> }] : []),
    // Everything else renders inside the AppShell (src/app/routes.tsx).
    ...SHELL_ROUTES,
  ]);
}
