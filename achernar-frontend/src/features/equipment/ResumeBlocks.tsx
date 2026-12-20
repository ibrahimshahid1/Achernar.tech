import { useStatusStore } from "@/lib/telemetry/statusStore";
import { operatorClears, resumeBlockTitle } from "@/lib/equipmentView";
import { Action } from "./Controls";

export default function ResumeBlocks() {
  const blocks = useStatusStore((s) => s.data?.resume_blocks);
  if (!blocks?.length) return null;
  return (
    <div
      role="alert"
      aria-label="Resume blocks"
      className="max-h-[25dvh] overflow-auto border-b border-border bg-surface-2 px-4 py-1"
    >
      {blocks.map((b) => {
        const title = resumeBlockTitle(b);
        return (
          <div className="flex flex-wrap items-center gap-2 text-sm" key={b.id}>
            <strong>{title} · Automatic captures blocked</strong>
            <span className="me-auto wrap-anywhere">{b.reason}</span>
            <Action
              action="equipment.clear_resume_block"
              label="Clear"
              size="sm"
              payload={{ id: b.id }}
              confirmation={
                title +
                ". " +
                (operatorClears(b)
                  ? "Check the rig before allowing automatic captures again."
                  : "This requests a manual safety resume and clears all safety blocks if the supervisor confirms it is safe.")
              }
            />
          </div>
        );
      })}
    </div>
  );
}
