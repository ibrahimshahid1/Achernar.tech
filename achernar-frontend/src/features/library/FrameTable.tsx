import { useCallback, useEffect, useMemo, useRef } from "react";
import { flexRender, getCoreRowModel, useReactTable, type ColumnDef } from "@tanstack/react-table";
import { useVirtualizer } from "@tanstack/react-virtual";
import { Button } from "@/components/ui/button";
import { NO_DATA } from "@/lib/format";
import { usePrefs } from "@/lib/theme/prefs";
import { useCoarsePointer } from "@/shell/usePointer";
import type { ArchiveFrame } from "./archive";
import { archiveNumber, archiveTime } from "./format";

const COLUMN_HEAD_HEIGHT = 32;

interface FrameTableProps {
  frames: ArchiveFrame[];
  selectedId?: string;
  onSelect: (frame: ArchiveFrame) => void;
}

export function FrameTable({ frames, selectedId, onSelect }: FrameTableProps) {
  const scroll = useRef<HTMLDivElement>(null);
  const dense = usePrefs((prefs) => prefs.density === "compact");
  const coarse = useCoarsePointer();
  const rowHeight = coarse ? 44 : dense ? 24 : 28;
  const columns = useMemo<ColumnDef<ArchiveFrame>[]>(() => [
    {
      id: "captured",
      header: "Captured (UTC)",
      cell: ({ row: { original: frame } }) => (
        <Button
          type="button"
          variant="ghost"
          size="sm"
          className="h-(--row-h) px-1 font-mono"
          aria-pressed={selectedId === frame.id}
          aria-label={`Review frame captured ${archiveTime(frame.capturedAt)} UTC`}
          onClick={() => onSelect(frame)}
        >
          {archiveTime(frame.capturedAt)}
        </Button>
      ),
    },
    { id: "camera", header: "Camera", cell: ({ row }) => row.original.camera ?? NO_DATA },
    { id: "exposure", header: "Exposure", cell: ({ row }) => archiveNumber(row.original.exposure, " s", 6) },
    { id: "hfr", header: "HFR", cell: ({ row }) => archiveNumber(row.original.hfr, " px") },
    { id: "fwhm", header: "FWHM", cell: ({ row }) => archiveNumber(row.original.fwhm, " px") },
    { id: "stars", header: "Stars", cell: ({ row }) => archiveNumber(row.original.starCount, "", 0) },
  ], [onSelect, selectedId]);
  // Table instances are mutable. Rendering reads their current row model.
  // eslint-disable-next-line react-hooks/incompatible-library
  const table = useReactTable({ data: frames, columns, getCoreRowModel: getCoreRowModel(), getRowId: (frame) => frame.id });
  const rows = table.getRowModel().rows;
  const rowVirtualizer = useVirtualizer({
    count: rows.length,
    getScrollElement: () => scroll.current,
    // The bottom separator is outside the control's row height.
    estimateSize: () => rowHeight + 1,
    scrollMargin: COLUMN_HEAD_HEIGHT,
    getItemKey: useCallback((index: number) => rows[index].id, [rows]),
    overscan: 5,
  });
  useEffect(() => rowVirtualizer.measure(), [rowHeight, rowVirtualizer]);
  const visible = rowVirtualizer.getVirtualItems();
  const above = (visible[0]?.start ?? COLUMN_HEAD_HEIGHT) - COLUMN_HEAD_HEIGHT;
  const below = rowVirtualizer.getTotalSize() - ((visible.at(-1)?.end ?? COLUMN_HEAD_HEIGHT) - COLUMN_HEAD_HEIGHT);

  return (
    <div
      ref={scroll}
      className="max-h-88 overflow-auto"
      tabIndex={0}
      role="region"
      aria-label="Scrollable frame table"
    >
      <table
        data-slot="library-frame-table"
        className="w-full border-separate border-spacing-0 text-sm whitespace-nowrap"
        aria-rowcount={rows.length + 1}
      >
        <caption className="sr-only">Archive frames</caption>
        <thead className="sticky top-0 z-10 bg-surface-2 text-fg-secondary">
          {table.getHeaderGroups().map((group) => (
            <tr key={group.id} className="h-8">
              {group.headers.map((header) => (
                <th key={header.id} scope="col" className="border-b border-border px-2 text-start font-medium">
                  {flexRender(header.column.columnDef.header, header.getContext())}
                </th>
              ))}
            </tr>
          ))}
        </thead>
        <tbody>
          {above > 0 ? <tr aria-hidden="true"><td colSpan={columns.length} style={{ height: above }} /></tr> : null}
          {visible.map((item) => {
            const row = rows[item.index];
            return (
              <tr
                key={row.id}
                data-frame-row
                aria-rowindex={item.index + 2}
                className={selectedId === row.id ? "bg-selection" : undefined}
                style={{ height: rowHeight }}
              >
                {row.getVisibleCells().map((cell) => (
                  <td key={cell.id} className="max-w-48 truncate border-b border-border-subtle px-2">
                    {flexRender(cell.column.columnDef.cell, cell.getContext())}
                  </td>
                ))}
              </tr>
            );
          })}
          {below > 0 ? <tr aria-hidden="true"><td colSpan={columns.length} style={{ height: below }} /></tr> : null}
        </tbody>
      </table>
    </div>
  );
}
