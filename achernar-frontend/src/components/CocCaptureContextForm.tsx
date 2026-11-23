import { useEffect, useState } from "react";
import { validCaptureContext, type CocCaptureContext } from "../api/coc";

export default function CocCaptureContextForm({ captureContext, busy, canApply, onApply, onEdit }: {
    captureContext: CocCaptureContext;
    busy: boolean;
    canApply: boolean;
    onApply: (capture: CocCaptureContext) => void;
    onEdit: () => void;
}) {
    const [draft, setDraft] = useState(captureContext);
    const [focalLength, setFocalLength] = useState("");
    const [barlow, setBarlow] = useState("");
    const signature = JSON.stringify(captureContext);
    useEffect(() => {
        setDraft(captureContext);
        setFocalLength(captureContext.optics.focal_length_mm?.toString() ?? "");
        setBarlow(captureContext.optics.barlow?.toString() ?? "");
        // Polling must not erase an operator's unfinished edits.
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [signature]);
    const edit = (value: CocCaptureContext) => { setDraft(value); onEdit(); };
    const name = (value: string) => value.trim() ? value : null;
    const capture: CocCaptureContext = { ...draft, optics: { ...draft.optics,
        focal_length_mm: focalLength.trim() ? Number(focalLength) : null,
        barlow: barlow.trim() ? Number(barlow) : null } };
    const valid = validCaptureContext(capture);
    const viewChanged = (view: CocCaptureContext["view"]) => {
        const kind = view === "telescope" ? "telescope" : view === "unknown" ? "unknown" : "lens";
        if (kind !== draft.optics.kind) { setFocalLength(""); setBarlow(""); }
        edit({ ...draft, view, optics: kind === draft.optics.kind ? draft.optics : {
            kind, lens_model: null, focal_length_mm: null, telescope: null, barlow: null } });
    };
    return <fieldset disabled={busy}>
        <legend>Camera view and optics</legend>
        <p>The models learned from processed fisheye all-sky images. Accuracy on your camera view is unmeasured, including with a wide-field lens. Telescope fields require a separate star-based assessment.</p>
        <div className="button-row">
            <label>View <select className="cam-select" value={draft.view}
                onChange={(event) => viewChanged(event.target.value as CocCaptureContext["view"])}>
                <option value="unknown">Unknown / not recorded</option>
                <option value="wide_field">Wide-field lens sky</option>
                <option value="all_sky">Fisheye all-sky</option>
                <option value="telescope">Telescope field</option>
            </select></label>
            <label>Camera body <input value={draft.camera_body ?? ""} maxLength={200} placeholder="Unknown"
                onChange={(event) => edit({ ...draft, camera_body: name(event.target.value) })} /></label>
            {draft.optics.kind === "lens" && <label>Lens <input value={draft.optics.lens_model ?? ""} maxLength={200} placeholder="Unknown"
                onChange={(event) => edit({ ...draft, optics: { ...draft.optics, lens_model: name(event.target.value) } })} /></label>}
            {draft.optics.kind === "telescope" && <label>Telescope <input value={draft.optics.telescope ?? ""} maxLength={200} placeholder="Unknown"
                onChange={(event) => edit({ ...draft, optics: { ...draft.optics, telescope: name(event.target.value) } })} /></label>}
            {draft.optics.kind !== "unknown" && <label>Focal length (mm) <input type="number" min="0" step="any" value={focalLength} placeholder="Unknown"
                onChange={(event) => { setFocalLength(event.target.value); onEdit(); }} /></label>}
            {draft.optics.kind === "telescope" && <label>Barlow magnification <input type="number" min="0" step="any" value={barlow} placeholder="Unknown"
                onChange={(event) => { setBarlow(event.target.value); onEdit(); }} /></label>}
        </div>
        <button className="btn" type="button" disabled={busy || !canApply || !valid} onClick={() => onApply(capture)}>Apply camera view</button>
        {!valid && <p>Use positive focal lengths and magnifications, or leave unknown values blank.</p>}
        <p>Leave unknown details blank. Apply again after swapping optics, zooming or reframing, then select a fresh sky region. Unknown and telescope views show diagnostic maps with cloud cover unavailable.</p>
    </fieldset>;
}
