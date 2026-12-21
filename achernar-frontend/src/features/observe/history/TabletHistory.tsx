import { useState, type ReactNode } from "react";
import { Button } from "@/components/ui/button";
import { Drawer, DrawerClose, DrawerContent, DrawerDescription, DrawerTitle } from "@/components/ui/drawer";
import type { HistoryPanel, HistoryView } from "./ObserveHistoryLayout";

const SNAPS = [0.4, 0.8];

export default function TabletHistory({
  panels,
  view,
  children,
}: {
  panels: readonly HistoryPanel[];
  view: HistoryView;
  children: ReactNode;
}) {
  const [snap, setSnap] = useState<number | string | null>(SNAPS[0]);
  return (
    <div className="shrink-0 border-t border-border">
      <div className="flex gap-1 px-2 py-1" aria-label="Observe history">
        {panels.map((panel) => (
          <Button key={panel} size="sm" variant="ghost" onClick={() => view.choose(panel)}>
            {panel}
          </Button>
        ))}
      </div>
      <Drawer
        open={view.open}
        onOpenChange={view.setOpen}
        snapPoints={SNAPS}
        activeSnapPoint={snap}
        setActiveSnapPoint={setSnap}
      >
        <DrawerContent className="h-[80dvh]">
          <DrawerTitle className="sr-only">Observe history</DrawerTitle>
          <DrawerDescription className="sr-only">Timeline, measurement trends and command activity.</DrawerDescription>
          <div
            className="grid min-h-0 grid-rows-[auto_minmax(0,1fr)] gap-1 p-1"
            style={{ height: `calc(${Number(snap ?? 0.4) * 100}dvh - 1.5rem)` }}
          >
            <div className="flex flex-wrap items-center gap-1 px-2 py-1">
              {panels.map((panel) => (
                <Button
                  key={panel}
                  size="sm"
                  variant="ghost"
                  aria-pressed={view.panel === panel}
                  onClick={() => view.choose(panel)}
                >
                  {panel}
                </Button>
              ))}
              <DrawerClose asChild>
                <Button size="sm" variant="ghost" className="ms-auto">
                  Close
                </Button>
              </DrawerClose>
            </div>
            {children}
          </div>
        </DrawerContent>
      </Drawer>
    </div>
  );
}
