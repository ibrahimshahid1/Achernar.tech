import { useEffect, useState } from "react";
import { NumericInput } from "@/components/instrument/NumericInput";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { NativeSelect, NativeSelectOption } from "@/components/ui/native-select";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { validCaptureContext, type CocCaptureContext } from "@/api/coc";
import { useResolvedTheme } from "@/lib/theme/prefs";

const VIEWS = [
  { value: "unknown", label: "Unknown / not recorded" },
  { value: "wide_field", label: "Wide-field lens sky" },
  { value: "all_sky", label: "Fisheye all-sky" },
  { value: "telescope", label: "Telescope field" },
] as const;

export default function CocCaptureContextForm({
  captureContext,
  busy,
  canApply,
  onApply,
  onEdit,
}: {
  captureContext: CocCaptureContext;
  busy: boolean;
  canApply: boolean;
  onApply: (capture: CocCaptureContext) => void;
  onEdit: () => void;
}) {
  const theme = useResolvedTheme();
  const [draft, setDraft] = useState(captureContext);
  const [focalLength, setFocalLength] = useState("");
  const [barlow, setBarlow] = useState("");
  const signature = JSON.stringify(captureContext);
  useEffect(() => {
    // Preserve the bound camera-view draft and its update timing (plan 8.6).
    // eslint-disable-next-line react-hooks/set-state-in-effect
    setDraft(captureContext);
    setFocalLength(captureContext.optics.focal_length_mm?.toString() ?? "");
    setBarlow(captureContext.optics.barlow?.toString() ?? "");
    // Polling must not erase an operator's unfinished edits.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [signature]);
  const edit = (value: CocCaptureContext) => {
    setDraft(value);
    onEdit();
  };
  const name = (value: string) => (value.trim() ? value : null);
  const capture: CocCaptureContext = {
    ...draft,
    optics: {
      ...draft.optics,
      focal_length_mm: focalLength.trim() ? Number(focalLength) : null,
      barlow: barlow.trim() ? Number(barlow) : null,
    },
  };
  const valid = validCaptureContext(capture);
  const viewChanged = (view: CocCaptureContext["view"]) => {
    const kind = view === "telescope" ? "telescope" : view === "unknown" ? "unknown" : "lens";
    if (kind !== draft.optics.kind) {
      setFocalLength("");
      setBarlow("");
    }
    edit({
      ...draft,
      view,
      optics:
        kind === draft.optics.kind
          ? draft.optics
          : {
              kind,
              lens_model: null,
              focal_length_mm: null,
              telescope: null,
              barlow: null,
            },
    });
  };
  return (
    <fieldset disabled={busy} className="grid min-w-0 gap-2 border border-border p-2">
      <legend className="px-1 text-sm font-semibold">Camera view and optics</legend>
      <p>
        The models learned from processed fisheye all-sky images. Accuracy on your camera view is unmeasured, including
        with a wide-field lens. Telescope fields require a separate star-based assessment.
      </p>
      <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
        <div className="grid min-w-0 gap-1">
          <span>View</span>
          {theme === "night" ? (
            <Select
              value={draft.view}
              disabled={busy}
              onValueChange={(value) => viewChanged(value as CocCaptureContext["view"])}
            >
              <SelectTrigger aria-label="View" className="w-full">
                <SelectValue />
              </SelectTrigger>
              <SelectContent position="popper">
                {VIEWS.map(({ value, label }) => (
                  <SelectItem key={value} value={value}>
                    {label}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          ) : (
            <NativeSelect
              aria-label="View"
              className="w-full"
              disabled={busy}
              value={draft.view}
              onChange={(event) => viewChanged(event.target.value as CocCaptureContext["view"])}
            >
              {VIEWS.map(({ value, label }) => (
                <NativeSelectOption key={value} value={value}>
                  {label}
                </NativeSelectOption>
              ))}
            </NativeSelect>
          )}
        </div>
        <label className="grid min-w-0 gap-1">
          Camera body{" "}
          <Input
            value={draft.camera_body ?? ""}
            maxLength={200}
            placeholder="Unknown"
            onChange={(event) => edit({ ...draft, camera_body: name(event.target.value) })}
          />
        </label>
        {draft.optics.kind === "lens" && (
          <label className="grid min-w-0 gap-1">
            Lens{" "}
            <Input
              value={draft.optics.lens_model ?? ""}
              maxLength={200}
              placeholder="Unknown"
              onChange={(event) =>
                edit({ ...draft, optics: { ...draft.optics, lens_model: name(event.target.value) } })
              }
            />
          </label>
        )}
        {draft.optics.kind === "telescope" && (
          <label className="grid min-w-0 gap-1">
            Telescope{" "}
            <Input
              value={draft.optics.telescope ?? ""}
              maxLength={200}
              placeholder="Unknown"
              onChange={(event) => edit({ ...draft, optics: { ...draft.optics, telescope: name(event.target.value) } })}
            />
          </label>
        )}
        {draft.optics.kind !== "unknown" && (
          <label className="grid min-w-0 gap-1">
            Focal length (mm){" "}
            <NumericInput
              label="Focal length (mm)"
              min="0"
              step="any"
              value={focalLength}
              disabled={busy}
              placeholder="Unknown"
              onValueChange={(value) => {
                setFocalLength(value);
                onEdit();
              }}
            />
          </label>
        )}
        {draft.optics.kind === "telescope" && (
          <label className="grid min-w-0 gap-1">
            Barlow magnification{" "}
            <NumericInput
              label="Barlow magnification"
              min="0"
              step="any"
              value={barlow}
              disabled={busy}
              placeholder="Unknown"
              onValueChange={(value) => {
                setBarlow(value);
                onEdit();
              }}
            />
          </label>
        )}
      </div>
      <Button
        variant="outline"
        className="justify-self-start"
        type="button"
        disabled={busy || !canApply || !valid}
        onClick={() => onApply(capture)}
      >
        Apply camera view
      </Button>
      {!valid && <p>Use positive focal lengths and magnifications, or leave unknown values blank.</p>}
      <p>
        Leave unknown details blank. Apply again after swapping optics, zooming or reframing, then select a fresh sky
        region. Unknown and telescope views show diagnostic maps with cloud cover unavailable.
      </p>
    </fieldset>
  );
}
