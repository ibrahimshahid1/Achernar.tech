/*
 * Toolbar (redesign plan 7.2, 3.9, 6.1.3).
 *
 * 36 px (32 px Compact, 48 px on coarse pointers), surface-2, no radius.
 * Items that do not fit move, from the end, into a "More" dropdown; pinned
 * items never move. Widths come from an inert, invisible copy of every item,
 * re-fitted by a ResizeObserver, so the bar never wraps or scrolls.
 *
 * Plan 7.2 sketches `{ children; overflow?: "menu" }`. Arbitrary children
 * cannot be turned into menu items, so items are data here; `leading` and
 * `trailing` hold free content that never overflows. A disabled item keeps
 * its reason visible next to it, and in the menu under its label.
 */

import { useLayoutEffect, useRef, useState, type ComponentProps, type KeyboardEvent, type ReactNode } from "react";
import { Check, Ellipsis } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { cn } from "@/lib/utils";
import { FOCUS_RING } from "./tones";
import { fitToolbarItems } from "./toolbarModel";

export interface ToolbarItem {
  id: string;
  /** Visible text; also the overflow menu entry. */
  label: string;
  icon?: ReactNode;
  onSelect?: () => void;
  /** Disables the item and shows this reason as visible text. */
  disabledReason?: string;
  /** A toggle: rendered with aria-pressed, and as a checkbox item in the menu. */
  pressed?: boolean;
  /** Never moves into the overflow menu. */
  pinned?: boolean;
  /** Custom inline content instead of the default button. In the menu the item shows `label`. */
  content?: ReactNode;
}

export interface ToolbarProps {
  /** Accessible name of the toolbar. */
  label: string;
  items: readonly ToolbarItem[];
  leading?: ReactNode;
  trailing?: ReactNode;
  overflow?: "menu" | "none";
  className?: string;
}

function InlineItem({ item, measuring = false }: { item: ToolbarItem; measuring?: boolean }) {
  if (item.content !== undefined) return <>{item.content}</>;
  const disabled = Boolean(item.disabledReason);
  return (
    <span className="inline-flex shrink-0 items-center gap-1">
      <Button
        type="button"
        variant="ghost"
        tabIndex={measuring ? -1 : undefined}
        disabled={disabled}
        aria-pressed={item.pressed}
        onClick={item.onSelect}
        className={cn(
          "h-(--control-h) gap-1.5 rounded-sm px-2 text-base text-fg disabled:text-fg-disabled",
          "aria-pressed:border-b-2 aria-pressed:border-b-link aria-pressed:bg-surface-3",
          FOCUS_RING,
        )}
      >
        {item.icon}
        {item.label}
      </Button>
      {item.disabledReason ? (
        <span className="whitespace-nowrap text-xs text-fg-tertiary">{item.disabledReason}</span>
      ) : null}
    </span>
  );
}

/* Spreads the Radix trigger props (handlers, ref, aria-expanded) onto the Button. */
function MoreTrigger({
  measuring = false,
  className,
  ...props
}: ComponentProps<typeof Button> & { measuring?: boolean }) {
  return (
    <Button
      type="button"
      variant="ghost"
      size="icon"
      tabIndex={measuring ? -1 : undefined}
      aria-label="More tools"
      {...props}
      className={cn("size-(--control-h) shrink-0 rounded-sm text-fg", FOCUS_RING, className)}
    >
      <Ellipsis aria-hidden="true" />
    </Button>
  );
}

/** The toolbar menu only needs flat commands and toggles. */
function MoreMenu({ items }: { items: readonly ToolbarItem[] }) {
  const [open, setOpen] = useState(false);
  const menu = useRef<HTMLDivElement>(null);
  const enterAtEnd = useRef(false);
  const enabledItems = () =>
    Array.from(menu.current?.querySelectorAll<HTMLButtonElement>('[role^="menuitem"]:not(:disabled)') ?? []);

  function navigate(event: KeyboardEvent<HTMLDivElement>) {
    const buttons = enabledItems();
    if (buttons.length === 0) return;
    const from = buttons.indexOf(document.activeElement as HTMLButtonElement);
    let target: HTMLButtonElement | undefined;
    switch (event.key) {
      case "ArrowDown":
        target = buttons[(from + 1) % buttons.length];
        break;
      case "ArrowUp":
        target = buttons[(from <= 0 ? buttons.length : from) - 1];
        break;
      case "Home":
        target = buttons[0];
        break;
      case "End":
        target = buttons.at(-1);
        break;
      case "Tab":
        setOpen(false);
        return;
      default: {
        if (event.key.length !== 1 || event.key === " " || event.metaKey || event.ctrlKey || event.altKey) return;
        const rotated = [...buttons.slice(from + 1), ...buttons.slice(0, from + 1)];
        target = rotated.find((button) => button.textContent?.trim().toLowerCase().startsWith(event.key.toLowerCase()));
      }
    }
    if (!target) return;
    event.preventDefault();
    target.focus();
  }

  return (
    <Popover open={open} onOpenChange={setOpen}>
      <PopoverTrigger asChild>
        <MoreTrigger
          aria-haspopup="menu"
          onKeyDown={(event) => {
            if (event.key !== "ArrowDown" && event.key !== "ArrowUp") return;
            event.preventDefault();
            enterAtEnd.current = event.key === "ArrowUp";
            setOpen(true);
          }}
        />
      </PopoverTrigger>
      <PopoverContent
        ref={menu}
        role="menu"
        aria-label="More tools"
        align="end"
        className="max-h-(--radix-popover-content-available-height) w-auto min-w-32 gap-0 overflow-y-auto p-1"
        onKeyDown={navigate}
        onOpenAutoFocus={(event) => {
          const available = enabledItems();
          const button = enterAtEnd.current ? available.at(-1) : available[0];
          enterAtEnd.current = false;
          if (!button) return;
          event.preventDefault();
          button.focus();
        }}
      >
        {items.map((item) => (
          <button
            key={item.id}
            type="button"
            role={item.pressed === undefined ? "menuitem" : "menuitemcheckbox"}
            aria-checked={item.pressed}
            tabIndex={-1}
            disabled={Boolean(item.disabledReason)}
            className={cn(
              "relative flex min-h-(--control-h) items-center gap-2 rounded-md px-2 py-1 text-left text-base",
              "select-none before:absolute before:inset-y-0 before:start-0 before:w-0.5",
              "hover:bg-selection focus:bg-selection focus:before:bg-link disabled:pointer-events-none",
              "disabled:text-fg-disabled [&_svg]:size-3.5 [&_svg]:shrink-0",
              FOCUS_RING,
              item.pressed !== undefined && "pe-8",
            )}
            onClick={() => {
              setOpen(false);
              item.onSelect?.();
            }}
          >
            {item.pressed === undefined && item.icon}
            <span className="flex min-w-0 flex-col">
              {item.label}
              {item.disabledReason && <span className="text-xs text-fg-tertiary">{item.disabledReason}</span>}
            </span>
            {item.pressed && <Check className="absolute end-2" aria-hidden="true" />}
          </button>
        ))}
      </PopoverContent>
    </Popover>
  );
}

export function Toolbar({ label, items, leading, trailing, overflow = "menu", className }: ToolbarProps) {
  const regionRef = useRef<HTMLDivElement>(null);
  const measureRef = useRef<HTMLDivElement>(null);
  const [visible, setVisible] = useState<readonly boolean[] | null>(null);
  const itemsKey = items
    .map((i) => [i.id, i.label, i.disabledReason ?? "", i.pinned ? 1 : 0].join("\u0000"))
    .join("\u0001");

  useLayoutEffect(() => {
    const region = regionRef.current;
    const measure = measureRef.current;
    if (overflow !== "menu" || !region || !measure) {
      setVisible(null);
      return;
    }
    const fit = () => {
      const nodes = Array.from(measure.querySelectorAll<HTMLElement>("[data-measure-item]"));
      const more = measure.querySelector<HTMLElement>("[data-measure-more]");
      const gap = Number.parseFloat(getComputedStyle(measure).columnGap) || 0;
      const next = fitToolbarItems(
        nodes.map((n) => n.getBoundingClientRect().width),
        nodes.map((n) => n.dataset.pinned === "true"),
        region.clientWidth,
        { gap, moreWidth: more?.getBoundingClientRect().width ?? 0 },
      );
      setVisible((prev) => (prev && prev.length === next.length && prev.every((v, i) => v === next[i]) ? prev : next));
    };
    fit();
    if (typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(fit);
    observer.observe(region);
    return () => observer.disconnect();
  }, [itemsKey, overflow]);

  const shows = (i: number) => visible === null || visible.length !== items.length || visible[i];
  const hidden = items.filter((_, i) => !shows(i));

  return (
    <div
      role="toolbar"
      aria-label={label}
      data-slot="toolbar"
      className={cn(
        "flex h-9 shrink-0 items-center gap-1 border-b border-border bg-surface-2 px-1",
        "pointer-fine:[[data-density=compact]_&]:h-8 pointer-coarse:h-12",
        className,
      )}
    >
      {leading ? <div className="flex shrink-0 items-center gap-1">{leading}</div> : null}
      <div ref={regionRef} data-slot="toolbar-items" className="relative flex min-w-0 flex-1 items-center gap-1">
        {items.map((item, i) => (shows(i) ? <InlineItem key={item.id} item={item} /> : null))}
        {hidden.length > 0 && <MoreMenu items={hidden} />}
        {overflow === "menu" ? (
          // Measuring copy: invisible, inert, clipped so it never causes scroll.
          <div aria-hidden="true" inert className="pointer-events-none invisible absolute inset-0 overflow-hidden">
            <div ref={measureRef} className="flex w-max items-center gap-1">
              {items.map((item) => (
                <div
                  key={item.id}
                  data-measure-item=""
                  data-pinned={item.pinned ? "true" : "false"}
                  className="flex shrink-0"
                >
                  <InlineItem item={item} measuring />
                </div>
              ))}
              <div data-measure-more="" className="flex shrink-0">
                <MoreTrigger measuring />
              </div>
            </div>
          </div>
        ) : null}
      </div>
      {trailing ? <div className="flex shrink-0 items-center gap-1">{trailing}</div> : null}
    </div>
  );
}
