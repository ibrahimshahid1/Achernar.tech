"""Local review API for the blinded COC labelling page (/label/coc).

Serves one prepared review packet (see ``ml.coc.local_data prepare``) to the
browser on 127.0.0.1 only:

    python -m ml.coc.review_server --root PACKET_DIR --port 8766

It serves the unchanged native preview, reads and writes the human class mask
(sky=0, cloud=1, contamination=2, unknown=255) and the independent usable-sky
region (0 outside, 255 or 1 inside), and seals or rejects a record through
``local_data.seal_review``. Every write is checked for native geometry, the
integer ontology and labels inside the region, then re-checked with
``local_data``'s own loader before it is kept.

It never reads model predictions, never paints or guesses labels, never
assigns a dataset role or approves training, and never writes to ``images/``.
"""
from __future__ import annotations

import argparse
import base64
import binascii
from collections import Counter
import io
import json
import os
from pathlib import Path
import re
import stat
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit, unquote

import numpy as np
from PIL import Image

from ml.coc import local_data
from ml.data_pipeline.public_common import sha256_file

HOST = "127.0.0.1"
DEFAULT_PORT = 8766
ALLOWED_ORIGINS = frozenset({"http://127.0.0.1:5173", "http://localhost:5173"})
ONTOLOGY = {"0": "sky", "1": "cloud", "2": "contamination", "255": "unknown_or_ignore"}
# The same integer sets local_data._arrays accepts; it re-checks every write.
LAYER_VALUES = {"mask": (0, 1, 2, 255), "region": (0, 1, 255)}
LAYER_MEANING = {"mask": "sky=0, cloud=1, contamination=2, unknown=255",
                 "region": "0 outside, 255 (or 1) inside"}
RECORD_FIELD = {"mask": "mask", "region": "roi"}
MAX_BODY_BYTES = 64 * 1024 * 1024
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
SAMPLE_ID = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
IMAGE_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png"}


class ReviewError(ValueError):
    """A refused request; the message is shown to the reviewer verbatim."""

    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


def decode_upload(data, layer, shape):
    """Decode an uploaded single-channel 8-bit PNG and check geometry and values."""
    if not isinstance(data, (bytes, bytearray)) or not data.startswith(PNG_SIGNATURE):
        raise ReviewError(f"The {layer} upload is not a PNG file")
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.format != "PNG":
                raise ReviewError(f"The {layer} upload is not a PNG file")
            if image.mode != "L":
                raise ReviewError(f"The {layer} must be a single-channel 8-bit grayscale PNG; "
                                  f"this upload has Pillow mode {image.mode}")
            if image.size != (shape[1], shape[0]):
                raise ReviewError(f"The {layer} is {image.size[0]}x{image.size[1]} pixels; this sample's "
                                  f"native size is {shape[1]}x{shape[0]}. Labels are never resized.")
            array = np.asarray(image).copy()
    except ReviewError:
        raise
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
        raise ReviewError(f"The {layer} PNG could not be decoded: {exc}") from exc
    _check_values(array, layer, shape)
    return array


def read_layer(path, layer, shape):
    """Read a mask or region file as local_data does (np.asarray of the decoded PNG)."""
    try:
        with Image.open(path) as image:
            array = np.asarray(image).copy()
    except (OSError, SyntaxError, ValueError) as exc:
        raise ReviewError(f"The {layer} file on disk could not be decoded: {exc}", 409) from exc
    try:
        _check_values(array, layer, shape)
    except ReviewError as exc:
        raise ReviewError(f"The {layer} file on disk is invalid: {exc}", 409) from exc
    return array


def _check_values(array, layer, shape):
    if array.ndim != 2 or array.dtype != np.uint8 or array.shape != tuple(shape):
        raise ReviewError(f"The {layer} must be a {shape[1]}x{shape[0]} single-channel 8-bit image")
    allowed = LAYER_VALUES[layer]
    bad = ~np.isin(array, allowed)
    if bad.any():
        values = np.unique(array[bad])[:8].tolist()
        raise ReviewError(f"The {layer} contains pixel values {values} at {int(bad.sum())} pixels; "
                          f"allowed values are {list(allowed)} ({LAYER_MEANING[layer]})")


def check_inside(mask, region):
    """Every labelled (non-255) mask pixel must lie inside the usable-sky region."""
    outside = (mask != 255) & (region == 0)
    count = int(outside.sum())
    if count:
        ys, xs = np.nonzero(outside)
        raise ReviewError(f"{count} labelled mask pixels lie outside the usable-sky region "
                          f"(first at x={int(xs[0])}, y={int(ys[0])}). Erase them to unknown (255) "
                          "or extend the region before saving.")


def encode_png(array):
    """Exact single-channel 8-bit PNG bytes, verified by decoding them again."""
    buffer = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(array, dtype=np.uint8)).save(buffer, format="PNG")
    data = buffer.getvalue()
    with Image.open(io.BytesIO(data)) as check:
        if check.mode != "L" or not np.array_equal(np.asarray(check), array):
            raise RuntimeError("PNG encoder did not round-trip exact integer label values")
    return data


def _write_atomic(path, data):
    path = Path(path)
    mode = stat.S_IMODE(path.stat().st_mode) if path.exists() else 0o644
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temporary, mode)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


class ReviewStore:
    """Packet access. One lock serialises every read-modify-write of the packet."""

    def __init__(self, root):
        self.root = Path(root).resolve()
        self.lock = threading.RLock()
        self._progress_cache = {}
        document, _ = local_data._read(self.root)
        if document.get("ontology") != ONTOLOGY:
            raise ValueError(f"Packet ontology {document.get('ontology')} differs from {ONTOLOGY}")

    # -- records -----------------------------------------------------------
    def _rows(self):
        return local_data._read(self.root)[1]

    def _row(self, sample_id):
        if not isinstance(sample_id, str) or not SAMPLE_ID.match(sample_id):
            raise ReviewError("Malformed sample ID", 404)
        matches = [r for r in self._rows() if r["sample_id"] == sample_id]
        if len(matches) != 1:
            raise ReviewError(f"Unknown sample ID: {sample_id}", 404)
        return matches[0]

    def _path(self, row, layer):
        return local_data._asset(self.root, row[RECORD_FIELD[layer]])

    @staticmethod
    def _shape(row):
        return (int(row["height"]), int(row["width"]))

    @staticmethod
    def _require_open(row):
        if row.get("review", {}).get("approved") is True:
            raise ReviewError("This sample is sealed. Reopen the approved record explicitly "
                              "(review.approved=false in records.jsonl) before changing its labels.", 409)

    def _progress(self, row):
        """Pixel counts of the files on disk, cached by file identity."""
        counts = {}
        for layer in ("mask", "region"):
            path = self._path(row, layer)
            info = path.stat()
            key = (str(path), info.st_mtime_ns, info.st_size)
            if key not in self._progress_cache:
                try:
                    array = read_layer(path, layer, self._shape(row))
                    value = int((array != 255).sum() if layer == "mask" else (array != 0).sum())
                except ReviewError:
                    value = None
                self._progress_cache[key] = value
            counts[layer] = self._progress_cache[key]
        return {"labelled_pixels": counts["mask"], "region_pixels": counts["region"]}

    def _summary(self, row):
        # Explicit whitelist: no model output, prior label or unlisted field reaches the page.
        review = row.get("review", {})
        approved = review.get("approved") is True
        state = ("rejected" if review.get("disposition") == "rejected" else "reviewed") if approved else "remaining"
        intact = None
        if approved:
            intact = (sha256_file(self._path(row, "mask")) == row.get("mask_sha256")
                      and sha256_file(self._path(row, "region")) == row.get("roi_sha256"))
        optics = row.get("optics") or {}
        return {"sample_id": row["sample_id"], "filename": row["filename"],
                "width": int(row["width"]), "height": int(row["height"]),
                "lens_model": optics.get("lens_model"), "focal_length_mm": optics.get("focal_length_mm"),
                "exposure_seconds": row.get("exposure_seconds"), "iso": row.get("iso"),
                "state": state, "sealed_files_intact": intact,
                "review": {"approved": approved, "disposition": review.get("disposition"),
                           "reviewed_by": review.get("reviewed_by"), "reason": review.get("reason")},
                "progress": self._progress(row)}

    def samples(self):
        with self.lock:
            document, rows = local_data._read(self.root)
            summaries = [self._summary(row) for row in rows]
        return {"packet": {"root": str(self.root), "schema_version": document["schema_version"],
                           "record_count": document["record_count"], "ontology": document["ontology"]},
                "counts": dict(Counter(s["state"] for s in summaries)), "samples": summaries}

    def sample(self, sample_id):
        with self.lock:
            return self._summary(self._row(sample_id))

    # -- assets ------------------------------------------------------------
    def image(self, sample_id):
        with self.lock:
            row = self._row(sample_id)
            path = local_data._asset(self.root, row["image"])
            content_type = IMAGE_TYPES.get(path.suffix.lower())
            if content_type is None:
                raise ReviewError(f"Unsupported preview type {path.suffix}", 409)
            return path.read_bytes(), content_type, row["image_sha256"]

    def layer_png(self, sample_id, layer):
        with self.lock:
            row = self._row(sample_id)
            return encode_png(read_layer(self._path(row, layer), layer, self._shape(row)))

    # -- writes ------------------------------------------------------------
    def put_layers(self, sample_id, mask_png=None, region_png=None):
        """Validate then atomically replace the mask and/or region; roll back on any failure."""
        if mask_png is None and region_png is None:
            raise ReviewError("Nothing to save: send a mask, a region or both")
        with self.lock:
            row = self._row(sample_id)
            self._require_open(row)
            shape = self._shape(row)
            paths = {layer: self._path(row, layer) for layer in ("mask", "region")}
            uploads = {"mask": mask_png, "region": region_png}
            arrays = {layer: decode_upload(data, layer, shape) if data is not None
                      else read_layer(paths[layer], layer, shape) for layer, data in uploads.items()}
            check_inside(arrays["mask"], arrays["region"])
            written = {layer: encode_png(arrays[layer]) for layer, data in uploads.items() if data is not None}
            self._replace(row, {paths[layer]: data for layer, data in written.items()})
            return self._summary(row)

    def _replace(self, row, contents, then=None):
        """Write files, re-check with local_data (and run ``then``); restore old bytes on failure."""
        previous = {path: path.read_bytes() for path in contents}
        try:
            for path, data in contents.items():
                _write_atomic(path, data)
            local_data._arrays(self.root, row, verify_labels=False)
            return then() if then else None
        except BaseException:
            for path, data in previous.items():
                _write_atomic(path, data)
            raise

    def seal(self, sample_id, body):
        reviewed_by, independent, blinded = _attestation(body)
        with self.lock:
            self._row(sample_id)
            record = local_data.seal_review(self.root, sample_id, reviewed_by,
                                            independent_roi=independent, blinded=blinded)
            return self._summary(record)

    def reject(self, sample_id, body):
        reviewed_by, independent, blinded = _attestation(body)
        reason = body.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise ReviewError("A rejected input requires a written reason")
        if not reviewed_by.strip() or not independent or not blinded:
            # Same rule seal_review enforces; checked first so no file is touched.
            raise ReviewError("A named person must explicitly attest independent ROI and blinded review")
        with self.lock:
            row = self._row(sample_id)
            self._require_open(row)
            height, width = self._shape(row)
            blank = {self._path(row, "mask"): encode_png(np.full((height, width), 255, np.uint8)),
                     self._path(row, "region"): encode_png(np.zeros((height, width), np.uint8))}
            record = self._replace(row, blank, then=lambda: local_data.seal_review(
                self.root, sample_id, reviewed_by, independent_roi=independent, blinded=blinded,
                reject_reason=reason))
            return self._summary(record)

    def verify(self):
        """The exact ``local_data verify`` check over the whole packet."""
        with self.lock:
            try:
                samples = local_data.load_local_dataset(self.root)
            except ValueError as exc:
                return {"ok": False, "error": str(exc)}
        return {"ok": True, "status": "human_adjudication_verified", "records": len(samples),
                "roles": dict(Counter(s["role"] for s in samples))}


def _attestation(body):
    if not isinstance(body, dict):
        raise ReviewError("Send a JSON object")
    reviewed_by = body.get("reviewed_by")
    if not isinstance(reviewed_by, str):
        raise ReviewError("reviewed_by must be the reviewer's name as text")
    # Only a literal JSON true counts as an attestation.
    return reviewed_by, body.get("attest_independent_roi") is True, body.get("attest_blinded") is True


def _b64(body, key):
    value = body.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ReviewError(f"{key} must be base64 text")
    try:
        return base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ReviewError(f"{key} is not valid base64: {exc}") from exc


class ReviewHandler(BaseHTTPRequestHandler):
    server_version = "COCReview/1"
    store: ReviewStore  # set by make_server

    # -- plumbing ----------------------------------------------------------
    def _origin_ok(self):
        origin = self.headers.get("Origin")
        return origin is None or origin in ALLOWED_ORIGINS

    def _host_ok(self):
        # Refuse DNS-rebinding requests that reach 127.0.0.1 under another name.
        port = self.server.server_address[1]
        return self.headers.get("Host") in {f"127.0.0.1:{port}", f"localhost:{port}"}

    def _send(self, status, body, content_type, extra=()):
        self.send_response(status)
        origin = self.headers.get("Origin")
        if origin in ALLOWED_ORIGINS:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        for name, value in extra:
            self.send_header(name, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, status, value):
        self._send(status, json.dumps(value, allow_nan=False).encode(), "application/json",
                   [("Cache-Control", "no-store")])

    def _body(self, content_type):
        given = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if given != content_type:
            raise ReviewError(f"Expected Content-Type {content_type}, got {given or 'none'}", 415)
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError as exc:
            raise ReviewError("Content-Length is required", 411) from exc
        if length < 0 or length > MAX_BODY_BYTES:
            raise ReviewError(f"Request body must be at most {MAX_BODY_BYTES} bytes", 413)
        return self.rfile.read(length)

    def _json_body(self):
        try:
            value = json.loads(self._body("application/json") or b"null")
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ReviewError(f"Request body is not valid JSON: {exc}") from exc
        if not isinstance(value, dict):
            raise ReviewError("Send a JSON object")
        return value

    def _route(self):
        parts = [unquote(p) for p in urlsplit(self.path).path.split("/") if p]
        if parts[:1] != ["api"]:
            raise ReviewError("Not found", 404)
        return parts[1:]

    def _dispatch(self, handler):
        try:
            if not self._host_ok():
                raise ReviewError("Requests must address 127.0.0.1 or localhost on this port", 403)
            if not self._origin_ok():
                raise ReviewError("This origin is not allowed to use the review API", 403)
            handler(self._route())
        except ReviewError as exc:
            self._json(exc.status, {"error": str(exc)})
        except ValueError as exc:  # local_data's refusals, verbatim
            self._json(400, {"error": str(exc)})
        except Exception as exc:  # noqa: BLE001 - reported to the page, never swallowed
            self._json(500, {"error": f"{type(exc).__name__}: {exc}"})

    # -- verbs -------------------------------------------------------------
    def do_OPTIONS(self):  # noqa: N802
        origin = self.headers.get("Origin")
        if origin not in ALLOWED_ORIGINS or not self._host_ok():
            self._json(403, {"error": "This origin is not allowed to use the review API"})
            return
        self._send(204, b"", "text/plain", [("Access-Control-Allow-Methods", "GET, PUT, POST, OPTIONS"),
                                            ("Access-Control-Allow-Headers", "Content-Type"),
                                            ("Access-Control-Max-Age", "600")])

    def do_GET(self):  # noqa: N802
        self._dispatch(self._get)

    def do_PUT(self):  # noqa: N802
        self._dispatch(self._put)

    def do_POST(self):  # noqa: N802
        self._dispatch(self._post)

    def _get(self, parts):
        store = self.store
        if parts == ["samples"]:
            return self._json(200, store.samples())
        if parts == ["verify"]:
            return self._json(200, store.verify())
        if len(parts) == 2 and parts[0] == "samples":
            return self._json(200, store.sample(parts[1]))
        if len(parts) == 3 and parts[0] == "samples" and parts[2] == "image":
            data, content_type, digest = store.image(parts[1])
            etag = f'"{digest}"'
            if self.headers.get("If-None-Match") == etag:
                self.send_response(304)
                self.send_header("ETag", etag)
                origin = self.headers.get("Origin")
                if origin in ALLOWED_ORIGINS:
                    self.send_header("Access-Control-Allow-Origin", origin)
                    self.send_header("Vary", "Origin")
                self.end_headers()
                return None
            return self._send(200, data, content_type, [("ETag", etag), ("Cache-Control", "no-cache")])
        if len(parts) == 3 and parts[0] == "samples" and parts[2] in LAYER_VALUES:
            return self._send(200, store.layer_png(parts[1], parts[2]), "image/png",
                              [("Cache-Control", "no-store")])
        raise ReviewError("Not found", 404)

    def _put(self, parts):
        store = self.store
        if len(parts) == 3 and parts[0] == "samples" and parts[2] in LAYER_VALUES:
            data = self._body("image/png")
            return self._json(200, store.put_layers(parts[1], **{f"{parts[2]}_png": data}))
        if len(parts) == 3 and parts[0] == "samples" and parts[2] == "labels":
            body = self._json_body()
            return self._json(200, store.put_layers(parts[1], mask_png=_b64(body, "mask_png"),
                                                    region_png=_b64(body, "region_png")))
        raise ReviewError("Not found", 404)

    def _post(self, parts):
        store = self.store
        if len(parts) == 3 and parts[0] == "samples" and parts[2] in {"seal", "reject"}:
            body = self._json_body()
            action = store.seal if parts[2] == "seal" else store.reject
            return self._json(200, action(parts[1], body))
        raise ReviewError("Not found", 404)

    def log_message(self, format, *args):  # noqa: A002 - BaseHTTPRequestHandler signature
        print(f"{self.address_string()} {format % args}", flush=True)


def make_server(root, port=DEFAULT_PORT):
    """Build (not start) a server bound to 127.0.0.1; port 0 picks a free port."""
    store = ReviewStore(root)
    handler = type("BoundReviewHandler", (ReviewHandler,), {"store": store})
    server = ThreadingHTTPServer((HOST, port), handler)
    server.daemon_threads = True
    return server


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", required=True, help="review packet directory (dataset.json, records.jsonl)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args(argv)
    server = make_server(args.root, args.port)
    store = server.RequestHandlerClass.store
    count = len(store._rows())
    print(f"COC review API on http://{HOST}:{server.server_address[1]} for {store.root} ({count} records). "
          "Ctrl-C stops it.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
