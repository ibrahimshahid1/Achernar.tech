/*
 * Client-side overlays (plan 6.1.2 "Overlays"): crosshair with a centre
 * reticle, the rule-of-thirds grid, and the pinned-point marker. They are
 * drawn in image coordinates inside one <g> whose transform the engine sets
 * on every draw, so pan and zoom never re-render React. Strokes use the
 * --ac-viz-cursor token (red-only in Night).
 */

import type { RefObject } from "react";

export interface ViewportOverlaysProps {
  /** The engine sets this group's transform (image px → well px) on every draw. */
  imageRef: RefObject<SVGGElement | null>;
  /** The engine translates this group to the pinned point. */
  pinRef: RefObject<SVGGElement | null>;
  width: number | null;
  height: number | null;
  crosshair: boolean;
  grid: boolean;
  pinned: boolean;
  radius: number | null;
  visible: boolean;
}

const STROKE = { className: "stroke-viz-cursor", fill: "none", strokeWidth: 1, vectorEffect: "non-scaling-stroke" } as const;

export function ViewportOverlays({ imageRef, pinRef, width, height, crosshair, grid, pinned, radius, visible }: ViewportOverlaysProps) {
  const w = width ?? 0;
  const h = height ?? 0;
  const ready = visible && w > 0 && h > 0;

  return (
    <svg aria-hidden="true" className="pointer-events-none absolute inset-0 size-full overflow-hidden">
      <g ref={imageRef}>
        {ready && crosshair ? (
          <g data-slot="crosshair">
            <line x1={w / 2} y1={0} x2={w / 2} y2={h} {...STROKE} />
            <line x1={0} y1={h / 2} x2={w} y2={h / 2} {...STROKE} />
            <circle cx={w / 2} cy={h / 2} r={Math.min(radius ?? Math.min(w, h) / 12, Math.min(w, h) / 2)} {...STROKE} />
          </g>
        ) : null}
        {ready && grid ? (
          <g data-slot="grid">
            <line x1={w / 3} y1={0} x2={w / 3} y2={h} {...STROKE} />
            <line x1={(2 * w) / 3} y1={0} x2={(2 * w) / 3} y2={h} {...STROKE} />
            <line x1={0} y1={h / 3} x2={w} y2={h / 3} {...STROKE} />
            <line x1={0} y1={(2 * h) / 3} x2={w} y2={(2 * h) / 3} {...STROKE} />
          </g>
        ) : null}
      </g>
      <g ref={pinRef} data-slot="pinned-point" visibility={ready && pinned ? "visible" : "hidden"}>
        <line x1={-12} y1={0} x2={-4} y2={0} {...STROKE} />
        <line x1={4} y1={0} x2={12} y2={0} {...STROKE} />
        <line x1={0} y1={-12} x2={0} y2={-4} {...STROKE} />
        <line x1={0} y1={4} x2={0} y2={12} {...STROKE} />
        <circle cx={0} cy={0} r={6} {...STROKE} />
      </g>
    </svg>
  );
}
