import type { ReactNode } from "react";
import { cn } from "@/lib/utils";

/** A workspace page body: scrolls inside itself; the document never scrolls (plan 6.0). */
export function PageScroll({ children, className }: { children: ReactNode; className?: string }) {
  return (
    <div data-slot="page-scroll" className={cn("h-full overflow-y-auto", className)}>
      <div className="mx-auto flex max-w-3xl flex-col gap-px bg-border sm:my-4 sm:border sm:border-border">{children}</div>
    </div>
  );
}
