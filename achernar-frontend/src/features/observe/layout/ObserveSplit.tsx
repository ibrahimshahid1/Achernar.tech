import { useId, useLayoutEffect, useRef, useState, type PointerEvent, type ReactNode } from "react";
import { cn } from "@/lib/utils";

interface ObserveSplitProps {
  axis: "width" | "height";
  label: string;
  /** Keep this much room available for the viewport. */
  frameMin: number;
  min: number;
  max: number;
  collapsed?: number;
  size: number;
  open: boolean;
  onChange(size: number, open: boolean): void;
  commit(size: number, open: boolean): void;
  children: ReactNode;
  secondary(open: boolean): ReactNode;
}

/** Observe has two panes per axis and only the side pane is resizable. */
export function ObserveSplit({
  axis,
  label,
  frameMin,
  min,
  max,
  collapsed = 0,
  size,
  open,
  onChange,
  commit,
  children,
  secondary,
}: ObserveSplitProps) {
  const root = useRef<HTMLDivElement>(null);
  const [extent, setExtent] = useState<number | null>(null);
  const drag = useRef<{ pointer: number; offset: number; size: number; open: boolean } | null>(null);
  const sideId = useId();
  const horizontal = axis === "width";

  useLayoutEffect(() => {
    if (!root.current) return;
    const observer = new ResizeObserver(([entry]) => {
      setExtent(Math.floor(entry.contentRect[axis]));
    });
    observer.observe(root.current);
    return () => observer.disconnect();
  }, [axis]);

  const maxFit = extent === null ? max : Math.min(max, extent - frameMin - 1);
  const canFit = maxFit >= min;
  const expanded = open && canFit;
  const width = expanded ? Math.min(maxFit, size) : collapsed;
  const clamp = (value: number) => Math.max(min, Math.min(maxFit, Math.round(value)));

  const fromEnd = (event: PointerEvent) => {
    const element = root.current;
    if (!element) return 0;
    const bounds = element.getBoundingClientRect();
    if (!horizontal) return bounds.bottom - event.clientY;
    const rtl = getComputedStyle(element).direction === "rtl";
    return rtl ? event.clientX - bounds.left : bounds.right - event.clientX;
  };

  return (
    <div ref={root} className={cn("flex min-h-0 min-w-0 flex-1", horizontal ? "flex-row" : "flex-col")}>
      <div className="flex min-h-0 min-w-0 flex-1 flex-col">{children}</div>
      {canFit && (
        <div
          role="separator"
          aria-label={label}
          aria-orientation={horizontal ? "vertical" : "horizontal"}
          aria-controls={sideId}
          aria-valuemin={collapsed}
          aria-valuemax={maxFit}
          aria-valuenow={width}
          tabIndex={0}
          className={cn(
            "relative z-10 shrink-0 touch-none bg-border after:absolute focus-visible:outline-2 focus-visible:outline-ring",
            horizontal
              ? "w-px cursor-col-resize after:inset-y-0 after:-inset-x-1.5 any-pointer-coarse:after:-inset-x-3"
              : "h-px cursor-row-resize after:inset-x-0 after:-inset-y-1.5 any-pointer-coarse:after:-inset-y-3",
          )}
          onPointerDown={(event) => {
            if (!event.isPrimary || event.button !== 0) return;
            event.currentTarget.setPointerCapture(event.pointerId);
            drag.current = { pointer: event.pointerId, offset: fromEnd(event) - width, size, open: expanded };
          }}
          onPointerMove={(event) => {
            const current = drag.current;
            if (!current || current.pointer !== event.pointerId) return;
            const proposed = fromEnd(event) - current.offset;
            current.open = proposed >= (min + collapsed) / 2;
            if (current.open) current.size = clamp(proposed);
            onChange(current.size, current.open);
          }}
          onLostPointerCapture={(event) => {
            const current = drag.current;
            if (!current || current.pointer !== event.pointerId) return;
            drag.current = null;
            commit(current.size, current.open);
          }}
          onDoubleClick={() => commit(size, !expanded)}
          onKeyDown={(event) => {
            const rtl = horizontal && getComputedStyle(event.currentTarget).direction === "rtl";
            const grow = horizontal ? (rtl ? "ArrowRight" : "ArrowLeft") : "ArrowUp";
            const shrink = horizontal ? (rtl ? "ArrowLeft" : "ArrowRight") : "ArrowDown";
            let nextSize = size;
            let nextOpen: boolean;
            switch (event.key) {
              case "Enter":
                nextOpen = !expanded;
                break;
              case "Home":
                nextOpen = false;
                break;
              case "End":
                nextSize = maxFit;
                nextOpen = true;
                break;
              case grow:
                nextSize = expanded ? clamp(width + (event.shiftKey ? 48 : 16)) : min;
                nextOpen = true;
                break;
              case shrink:
                nextOpen = expanded && width > min;
                nextSize = nextOpen ? clamp(width - (event.shiftKey ? 48 : 16)) : size;
                break;
              default:
                return;
            }
            event.preventDefault();
            commit(nextSize, nextOpen);
          }}
        />
      )}
      <div
        id={sideId}
        className="min-h-0 min-w-0 shrink-0 overflow-hidden"
        style={{
          [axis]: width,
          [horizontal ? "maxWidth" : "maxHeight"]: `max(${collapsed}px, calc(100% - ${frameMin + 1}px))`,
        }}
        hidden={!expanded && collapsed === 0}
      >
        {secondary(expanded)}
      </div>
    </div>
  );
}
