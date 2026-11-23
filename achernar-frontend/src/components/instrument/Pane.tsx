/*
 * Pane and PanelHeader (redesign plan 1.2 "Panes, not cards", 3.8, 3.9, 7.2).
 *
 * A pane is a flat surface-1 region: no radius, no shadow, no border of its
 * own (panes meet on the 1 px lines of the layout). Its header is 28 px
 * (40 px on coarse pointers) with a text-micro title and a hairline below.
 * A collapsible pane puts the title in a disclosure button; collapse is
 * instant (no transform motion; Night has no motion at all).
 */

import { useId, useState, type ComponentProps, type ReactNode } from "react";
import { ChevronDown, ChevronRight } from "lucide-react";
import { cn } from "@/lib/utils";
import { FOCUS_RING } from "./tones";

type HeadingLevel = 2 | 3 | 4;

export interface PanelHeaderProps {
  title: ReactNode;
  actions?: ReactNode;
  /** id of the title element, for aria-labelledby. */
  titleId?: string;
  headingLevel?: HeadingLevel;
  /** When set, the title becomes a disclosure button for the element `controls` names. */
  collapse?: { collapsed: boolean; onToggle: () => void; controls: string };
  className?: string;
}

export function PanelHeader({ title, actions, titleId, headingLevel = 2, collapse, className }: PanelHeaderProps) {
  const Heading = `h${headingLevel}` as const;
  const Chevron = collapse?.collapsed ? ChevronRight : ChevronDown;
  return (
    <header
      data-slot="panel-header"
      className={cn(
        "flex h-7 shrink-0 items-center gap-2 border-b border-border bg-surface-1 px-2 pointer-coarse:h-10",
        className,
      )}
    >
      <Heading id={titleId} className="flex min-w-0 flex-1 text-micro uppercase text-fg-secondary">
        {collapse ? (
          <button
            type="button"
            aria-expanded={!collapse.collapsed}
            aria-controls={collapse.controls}
            onClick={collapse.onToggle}
            className={cn("-mx-1 inline-flex min-w-0 items-center gap-1 rounded-sm px-1 hover:text-fg", FOCUS_RING)}
          >
            <Chevron aria-hidden="true" size={14} strokeWidth={1.5} nonScalingStroke className="shrink-0" />
            <span className="min-w-0 break-words text-start">{title}</span>
          </button>
        ) : (
          <span className="min-w-0 break-words">{title}</span>
        )}
      </Heading>
      {actions ? <div className="flex shrink-0 items-center gap-1">{actions}</div> : null}
    </header>
  );
}

export interface PaneProps extends Omit<ComponentProps<"section">, "title"> {
  title: ReactNode;
  actions?: ReactNode;
  collapsible?: boolean;
  /** Controlled collapse state. */
  collapsed?: boolean;
  defaultCollapsed?: boolean;
  onCollapsedChange?: (collapsed: boolean) => void;
  headingLevel?: HeadingLevel;
  bodyClassName?: string;
}

export function Pane({
  title,
  actions,
  collapsible = false,
  collapsed: collapsedProp,
  defaultCollapsed = false,
  onCollapsedChange,
  headingLevel,
  id,
  className,
  bodyClassName,
  children,
  ...rest
}: PaneProps) {
  const autoId = useId();
  const baseId = id ?? autoId;
  const titleId = `${baseId}-title`;
  const bodyId = `${baseId}-body`;
  const [uncontrolled, setUncontrolled] = useState(defaultCollapsed);
  const collapsed = collapsible && (collapsedProp ?? uncontrolled);

  const toggle = () => {
    const next = !collapsed;
    if (collapsedProp === undefined) setUncontrolled(next);
    onCollapsedChange?.(next);
  };

  return (
    <section
      {...rest}
      id={id}
      data-slot="pane"
      data-collapsed={collapsed || undefined}
      aria-labelledby={titleId}
      className={cn("flex min-h-0 min-w-0 flex-col bg-surface-1 text-fg", className)}
    >
      <PanelHeader
        title={title}
        actions={actions}
        titleId={titleId}
        headingLevel={headingLevel}
        collapse={collapsible ? { collapsed, onToggle: toggle, controls: bodyId } : undefined}
      />
      <div id={bodyId} hidden={collapsed} data-slot="pane-body" className={cn("min-h-0 flex-1 overflow-auto", bodyClassName)}>
        {children}
      </div>
    </section>
  );
}
