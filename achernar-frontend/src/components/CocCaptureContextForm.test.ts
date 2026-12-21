import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { emptyCaptureContext } from "../api/coc";
import CocCaptureContextForm from "@/features/intelligence/cloud/CocCaptureContextForm";

describe("COC camera-view declaration", () => {
    it("explains source transfer, preserves unknowns and offers the actual optics choices", () => {
        const html = renderToStaticMarkup(createElement(CocCaptureContextForm, {
            captureContext: emptyCaptureContext(), busy: false, canApply: false, onApply: () => {}, onEdit: () => {},
        }));
        expect(html).toContain("processed fisheye all-sky images");
        expect(html).toContain("Accuracy on your camera view is unmeasured");
        expect(html).toContain("Wide-field lens sky");
        expect(html).toContain("Telescope field");
        expect(html).toContain("Unknown / not recorded");
        expect(html).toContain("Leave unknown details blank");
        expect(html).toContain("disabled=\"\"");
    });
});
