/*
 * `*` (plan 5.2): a pane that says nothing is here, with links, instead of
 * a silent redirect.
 */

import { Link, useLocation } from "react-router-dom";
import { Pane, StatusChip } from "@/components/instrument";
import { LEGACY_PATH, SETTINGS_ENTRY, WORKSPACES } from "@/shell/workspaces";
import { PageScroll } from "@/shell/WorkspacePanes";

export default function NotFound() {
  const { pathname } = useLocation();
  return (
    <PageScroll>
      <Pane title="Not found" data-page="not-found">
        <div className="flex max-w-prose flex-col gap-3 p-4">
          <StatusChip level="unknown" label="No page at this address" detail={pathname} size="md" />
          <p className="text-base text-fg-secondary">Go to one of these instead:</p>
          <ul className="flex flex-col gap-1 text-base">
            {WORKSPACES.map((ws) => (
              <li key={ws.id}>
                <Link to={ws.path}>{ws.planned ? `${ws.label} (Planned)` : ws.label}</Link>
              </li>
            ))}
            <li><Link to={SETTINGS_ENTRY.path}>{SETTINGS_ENTRY.label}</Link></li>
            <li><Link to={LEGACY_PATH}>Legacy console</Link></li>
          </ul>
        </div>
      </Pane>
    </PageScroll>
  );
}
