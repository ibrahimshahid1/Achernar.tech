import { useEffect, useRef, useState, type KeyboardEvent, type PointerEvent } from "react";
import { useInfiniteQuery, useQuery } from "@tanstack/react-query";
import { Button } from "@/components/ui/button";
import { KeyValueList, Pane } from "@/components/instrument";
import { NO_DATA } from "@/lib/format";
import { cn } from "@/lib/utils";
import { nextCursor, readAssets, readThumbnail, uniqueRows, type ArchiveFrame } from "./archive";
import { archiveNumber, archiveSize, archiveTime } from "./format";

function useThumbnail(base: string, frame: ArchiveFrame | null) {
  return useQuery({
    queryKey: ["library", base, "thumbnail", frame?.id],
    enabled: frame?.thumbnailAvailable === true,
    queryFn: ({ signal }) => readThumbnail(base, frame!.id, signal),
    staleTime: Infinity,
    gcTime: 0,
    retry: false,
    networkMode: "always",
  });
}

interface PreviewImageProps {
  blob: Blob;
  label: string;
  visible: boolean;
  onLoad: () => void;
  onError: () => void;
}

function PreviewImage({ blob, label, visible, onLoad, onError }: PreviewImageProps) {
  const image = useRef<HTMLImageElement>(null);
  useEffect(() => {
    const element = image.current;
    if (!element) return;
    const url = URL.createObjectURL(blob);
    element.src = url;
    return () => {
      element.removeAttribute("src");
      URL.revokeObjectURL(url);
    };
  }, [blob]);
  return (
    <div className={cn("absolute inset-0 flex items-center justify-center p-3", !visible && "invisible")}>
      <img
        ref={image}
        alt={label}
        className="block max-h-full max-w-full object-contain"
        onLoad={onLoad}
        onError={onError}
      />
    </div>
  );
}

function Assets({ base, frameId }: { base: string; frameId: string }) {
  const assets = useInfiniteQuery({
    queryKey: ["library", base, "assets", frameId],
    initialPageParam: null as string | null,
    queryFn: ({ signal, pageParam }) => readAssets(base, frameId, pageParam, signal),
    getNextPageParam: (page, _pages, _last, cursors) => nextCursor(page, cursors),
    retry: false,
    networkMode: "always",
  });
  const rows = uniqueRows(assets.data?.pages ?? []);
  return (
    <section aria-label="Recorded assets" className="grid gap-2 border-t border-border p-3">
      <h3 className="text-sm font-semibold">Recorded assets</h3>
      {assets.isPending ? <p role="status" className="text-sm text-fg-secondary">Loading assets…</p> : null}
      {assets.isError ? (
        <div className="flex flex-wrap items-center gap-2">
          <p role="status" className="text-sm text-fg-secondary">The asset list is unavailable.</p>
          <Button variant="outline" size="sm" onClick={() => void assets.refetch()}>Retry assets</Button>
        </div>
      ) : null}
      {assets.isSuccess && rows.length === 0 ? <p className="text-sm text-fg-secondary">No recorded assets.</p> : null}
      {rows.length > 0 ? (
        <ul className="divide-y divide-border-subtle text-sm">
          {rows.map((asset) => (
            <li key={asset.id} className="grid gap-1 py-2">
              <span className="wrap-anywhere">{asset.role.replaceAll("_", " ")}{asset.variant > 0 ? ` · Variant ${asset.variant}` : ""}</span>
              <span className="text-fg-secondary wrap-anywhere">
                {[asset.mediaType, asset.width && asset.height ? archiveSize(asset.width, asset.height) : null,
                  asset.bitDepth !== null ? `${asset.bitDepth}-bit` : null,
                  asset.bytes !== null ? archiveNumber(asset.bytes, " bytes", 0) : null].filter(Boolean).join(" · ") || NO_DATA}
              </span>
            </li>
          ))}
        </ul>
      ) : null}
      {assets.hasNextPage ? (
        <Button variant="outline" size="sm" className="justify-self-start" disabled={assets.isFetchingNextPage} onClick={() => void assets.fetchNextPage()}>
          Load more assets
        </Button>
      ) : null}
    </section>
  );
}

interface FrameReviewProps {
  base: string;
  frame: ArchiveFrame | null;
  reference: ArchiveFrame | null;
  onReference: (frame: ArchiveFrame | null) => void;
}

export function FrameReview({ base, frame, reference, onReference }: FrameReviewProps) {
  const comparison = reference?.id !== frame?.id && frame ? reference : null;
  const current = useThumbnail(base, frame);
  const pinned = useThumbnail(base, comparison);
  const [assessment, setAssessment] = useState(true);
  const [held, setHeld] = useState<string | null>(null);
  const [decoded, setDecoded] = useState<Blob | null>(null);
  const [decodedPin, setDecodedPin] = useState<Blob | null>(null);
  const [broken, setBroken] = useState<Blob | null>(null);
  const [brokenPin, setBrokenPin] = useState<Blob | null>(null);
  const pair = frame && comparison ? `${frame.id}\0${comparison.id}` : null;
  const currentImage = current.data;
  const referenceImage = pinned.data;
  const currentFailed = current.isError || (currentImage !== undefined && broken === currentImage);
  const comparisonFailed = pinned.isError || (referenceImage !== undefined && brokenPin === referenceImage);
  const currentReady = currentImage !== undefined && decoded === currentImage && !currentFailed;
  const canCompare = currentReady && referenceImage !== undefined && decodedPin === referenceImage && !comparisonFailed && pair !== null;
  const showingPinned = canCompare && held === pair;

  function startHold(event: PointerEvent<HTMLButtonElement>) {
    if (event.button !== 0 || !canCompare) return;
    event.currentTarget.setPointerCapture(event.pointerId);
    setHeld(pair);
  }

  function holdKey(event: KeyboardEvent<HTMLButtonElement>) {
    if (event.key !== " " && event.key !== "Enter") return;
    event.preventDefault();
    if (event.type === "keydown" && canCompare) setHeld(pair);
    else setHeld(null);
  }

  return (
    <Pane title="Frame review" data-library-review="true">
      {frame === null ? <p className="p-3 text-sm text-fg-secondary">Select a frame to review its archive thumbnail.</p> : (
        <>
          <div className="grid gap-2 p-3">
            <figure className="grid gap-1.5">
              <div
                data-slot="library-assessment"
                data-assessment={assessment}
                className="relative grid min-h-48 place-items-center bg-viewport sm:min-h-64"
              >
                {currentImage && !currentFailed ? (
                  <PreviewImage
                    blob={currentImage}
                    label="Selected frame thumbnail"
                    visible={currentReady && !showingPinned}
                    onLoad={() => setDecoded(currentImage)}
                    onError={() => setBroken(currentImage)}
                  />
                ) : null}
                {referenceImage && !comparisonFailed ? (
                  <PreviewImage
                    blob={referenceImage}
                    label="Pinned comparison thumbnail"
                    visible={showingPinned}
                    onLoad={() => setDecodedPin(referenceImage)}
                    onError={() => setBrokenPin(referenceImage)}
                  />
                ) : null}
                {!currentReady ? (
                  <p role="status" className="relative px-3 text-center text-sm text-well-fg">
                    {frame.thumbnailAvailable && !currentFailed ? "Loading thumbnail…" : "Thumbnail unavailable for this frame."}
                  </p>
                ) : null}
              </div>
              <figcaption className="text-xs text-fg-secondary">
                {showingPinned ? "Pinned comparison · display JPEG" : "Archive preview · display JPEG"}
              </figcaption>
            </figure>
            <div className="flex flex-wrap items-center gap-2">
              <Button type="button" variant="outline" size="sm" aria-pressed={assessment} onClick={() => setAssessment((value) => !value)}>
                Assessment frame
              </Button>
              <Button
                type="button"
                variant="outline"
                size="sm"
                disabled={!currentReady}
                onClick={() => {
                  setHeld(null);
                  onReference(reference?.id === frame.id ? null : frame);
                }}
              >
                {reference?.id === frame.id ? "Unpin reference" : "Pin as reference"}
              </Button>
              {comparison ? (
                <Button
                  type="button"
                  variant="outline"
                  size="sm"
                  disabled={!canCompare}
                  aria-pressed={showingPinned}
                  className="touch-none"
                  onPointerDown={startHold}
                  onPointerUp={() => setHeld(null)}
                  onPointerCancel={() => setHeld(null)}
                  onLostPointerCapture={() => setHeld(null)}
                  onBlur={() => setHeld(null)}
                  onKeyDown={holdKey}
                  onKeyUp={holdKey}
                >
                  Hold to compare
                </Button>
              ) : null}
              {current.isError ? <Button variant="outline" size="sm" onClick={() => void current.refetch()}>Retry thumbnail</Button> : null}
            </div>
            {reference?.id === frame.id ? <p className="text-xs text-fg-secondary">Select a second frame to compare with this reference.</p> : null}
            {comparisonFailed ? <p role="status" className="text-xs text-fg-secondary">The pinned thumbnail is unavailable.</p> : null}
            <p className="text-xs text-fg-secondary">Archive review is read-only. This daemon does not record approval or rejection.</p>
          </div>
          <KeyValueList
            dense
            aria-label="Recorded frame metadata"
            className="border-t border-border wrap-anywhere"
            rows={[
              { key: "Captured (UTC)", value: archiveTime(frame.capturedAt) },
              { key: "Camera", value: frame.camera ?? NO_DATA },
              { key: "Rig", value: frame.rig ?? NO_DATA },
              { key: "Capture type", value: frame.kind ?? NO_DATA },
              { key: "Sensor dimensions", value: archiveSize(frame.width, frame.height) },
              { key: "Exposure", value: archiveNumber(frame.exposure, " s", 6) },
              { key: "ISO", value: archiveNumber(frame.iso, "", 0) },
              { key: "Gain", value: archiveNumber(frame.gain) },
              { key: "Filter", value: frame.filter ?? NO_DATA },
              { key: "Temperature", value: archiveNumber(frame.temperature, " °C") },
            ]}
          />
          <Assets base={base} frameId={frame.id} />
        </>
      )}
    </Pane>
  );
}
