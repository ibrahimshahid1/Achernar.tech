"""Synthetic fixtures check the local review API's intake rules, never label quality."""
import base64
import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import threading
import urllib.error
import urllib.request

import numpy as np
from PIL import Image
import pytest

from ml.coc import local_data, review_server
from ml.coc.local_data import prepare_review
from ml.data_pipeline.public_common import sha256_file

REPO = Path(__file__).resolve().parents[2]
W, H = 8, 6
ORIGIN = "http://127.0.0.1:5173"


def png(array):
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return buffer.getvalue()


def decode(data):
    with Image.open(io.BytesIO(data)) as image:
        return image.mode, np.asarray(image).copy()


def read_rows(root):
    return [json.loads(line) for line in (root / "records.jsonl").read_text().splitlines()]


def tree_hashes(*paths):
    result = {}
    for path in paths:
        files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file())
        result.update({str(p): sha256_file(p) for p in files})
    return result


@pytest.fixture
def packet(tmp_path):
    rows = []
    sources = tmp_path / "sources"
    sources.mkdir()
    for i in range(3):
        path = sources / f"input-{i}.png"
        rgb = np.zeros((H, W, 3), np.uint8)
        rgb[:, :, 1] = np.arange(W)[None] * 20 + i
        Image.fromarray(rgb).save(path)
        original = hashlib.sha256(f"original-{i}".encode()).hexdigest()
        rows.append({"filename": f"original-{i}.CR3", "original_sha256": original,
                     "ancestor_id": "sha256:" + original, "preview_path": str(path),
                     "preview_sha256": sha256_file(path),
                     "preview_rgb_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
                     "preview_width": str(W), "preview_height": str(H), "camera_model": "Fixture camera",
                     "lens_model": "Fixture lens", "focal_length_mm": "18",
                     "conservative_split_group": local_data.EXISTING_GROUP, "capture_family_proxy": f"run-{i}",
                     "iso": "800", "exposure_seconds": "4", "render_contract": "native RGB fixture"})
    inventory = tmp_path / "inventory.csv"
    with inventory.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    root = tmp_path / "packet"
    prepare_review(inventory, root, limit=3)
    return root


class Client:
    def __init__(self, base):
        self.base = base

    def request(self, method, path, body=None, content_type=None, origin=ORIGIN, headers=None):
        request = urllib.request.Request(self.base + path, data=body, method=method)
        if content_type:
            request.add_header("Content-Type", content_type)
        if origin:
            request.add_header("Origin", origin)
        for name, value in (headers or {}).items():
            request.add_header(name, value)
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                return response.status, response.headers, response.read()
        except urllib.error.HTTPError as error:
            return error.code, error.headers, error.read()

    def json(self, method, path, value=None, **kwargs):
        body = None if value is None else json.dumps(value).encode()
        status, headers, data = self.request(method, path, body, "application/json" if body else None, **kwargs)
        return status, json.loads(data) if data else None

    def put_png(self, sample_id, layer, data):
        status, _, body = self.request("PUT", f"/api/samples/{sample_id}/{layer}", data, "image/png")
        return status, json.loads(body)

    def put_labels(self, sample_id, mask=None, region=None):
        value = {}
        if mask is not None:
            value["mask_png"] = base64.b64encode(png(mask)).decode()
        if region is not None:
            value["region_png"] = base64.b64encode(png(region)).decode()
        return self.json("PUT", f"/api/samples/{sample_id}/labels", value)


@pytest.fixture
def api(packet):
    server = review_server.make_server(packet, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield Client(f"http://127.0.0.1:{server.server_address[1]}"), server
    server.shutdown()
    server.server_close()


def region_box():
    region = np.zeros((H, W), np.uint8)
    region[1:5, 1:7] = 255
    return region


def labels_inside():
    mask = np.full((H, W), 255, np.uint8)
    mask[2, 2:5] = [0, 1, 2]
    return mask


ATTEST = {"reviewed_by": "Fixture Reviewer", "attest_independent_roi": True, "attest_blinded": True}


def test_lists_whitelisted_records_on_loopback_with_dev_cors_only(api, packet):
    client, server = api
    assert server.server_address[0] == "127.0.0.1"
    status, headers, body = client.request("GET", "/api/samples")
    assert status == 200 and headers["Access-Control-Allow-Origin"] == ORIGIN
    listing = json.loads(body)
    assert listing["packet"]["root"] == str(packet.resolve())
    assert listing["counts"] == {"remaining": 3}
    sample = listing["samples"][0]
    assert set(sample) == {"sample_id", "filename", "width", "height", "lens_model", "focal_length_mm",
                           "exposure_seconds", "iso", "state", "sealed_files_intact", "review", "progress"}
    assert sample["progress"] == {"labelled_pixels": 0, "region_pixels": 0}
    assert (sample["width"], sample["height"]) == (W, H)

    status, headers, _ = client.request("GET", "/api/samples", origin="http://evil.example")
    assert status == 403 and "Access-Control-Allow-Origin" not in headers
    status, headers, _ = client.request("OPTIONS", "/api/samples/x/labels", origin="http://localhost:5173",
                                        headers={"Access-Control-Request-Method": "PUT"})
    assert status == 204 and "PUT" in headers["Access-Control-Allow-Methods"]
    assert headers["Access-Control-Allow-Origin"] == "http://localhost:5173"
    status, _, _ = client.request("GET", "/api/samples", headers={"Host": "rebound.example:8766"})
    assert status == 403


def test_serves_unchanged_native_image_and_blank_layers(api, packet):
    client, _ = api
    row = read_rows(packet)[0]
    status, headers, body = client.request("GET", f"/api/samples/{row['sample_id']}/image")
    assert status == 200 and body == (packet / row["image"]).read_bytes()
    assert headers["Content-Type"] == "image/png"
    status, _, _ = client.request("GET", f"/api/samples/{row['sample_id']}/image",
                                  headers={"If-None-Match": f'"{row["image_sha256"]}"'})
    assert status == 304
    for layer, value in (("mask", 255), ("region", 0)):
        status, _, body = client.request("GET", f"/api/samples/{row['sample_id']}/{layer}")
        mode, array = decode(body)
        assert status == 200 and mode == "L" and array.shape == (H, W) and (array == value).all()
    assert client.request("GET", "/api/samples/review-999-unknown/mask")[0] == 404
    assert client.request("GET", "/api/samples/..%2Fdataset.json/mask")[0] == 404


@pytest.mark.parametrize("layer,data,message", [
    ("mask", png(np.full((H, W - 1), 255, np.uint8)), "native size"),
    ("mask", png(np.full((H, W, 3), 255, np.uint8)), "single-channel 8-bit"),
    ("mask", png(np.full((H, W), 3, np.uint8)), "allowed values are [0, 1, 2, 255]"),
    ("region", png(np.full((H, W), 128, np.uint8)), "allowed values are [0, 1, 255]"),
    ("region", png(np.full((H, W), 255, np.uint16)), "single-channel 8-bit"),
    ("mask", b"not a png", "not a PNG"),
])
def test_refuses_wrong_geometry_mode_or_values_and_keeps_files(api, packet, layer, data, message):
    client, _ = api
    row = read_rows(packet)[0]
    before = tree_hashes(packet)
    status, body = client.put_png(row["sample_id"], layer, data)
    assert status == 400 and message in body["error"]
    assert tree_hashes(packet) == before


def test_labels_outside_region_are_refused_in_every_write_order(api, packet):
    client, _ = api
    sample_id = read_rows(packet)[0]["sample_id"]
    before = tree_hashes(packet)
    mask = labels_inside()
    status, body = client.put_png(sample_id, "mask", png(mask))  # region on disk is still empty
    assert status == 400 and "3 labelled mask pixels lie outside" in body["error"]
    outside = mask.copy()
    outside[0, 0] = 1
    status, body = client.put_labels(sample_id, outside, region_box())
    assert status == 400 and "1 labelled mask pixels lie outside" in body["error"] and "x=0, y=0" in body["error"]
    assert tree_hashes(packet) == before

    assert client.put_labels(sample_id, mask, region_box())[0] == 200
    shrunk = np.zeros((H, W), np.uint8)
    shrunk[4:5, 1:7] = 255
    status, body = client.put_png(sample_id, "region", png(shrunk))
    assert status == 400 and "outside the usable-sky region" in body["error"]


def test_seal_and_reject_round_trip_passes_local_data_verify_and_keeps_originals(api, packet):
    client, _ = api
    rows = read_rows(packet)
    sources = packet.parent / "sources"
    originals = tree_hashes(packet / "images", packet / "inventory.csv", packet / "dataset.json", sources)
    sealed, rejected, invalid = (r["sample_id"] for r in rows)

    status, summary = client.put_labels(sealed, labels_inside(), region_box())
    assert status == 200 and summary["progress"] == {"labelled_pixels": 3, "region_pixels": 24}
    mode, written = decode((packet / rows[0]["mask"]).read_bytes())
    assert mode == "L" and np.array_equal(written, labels_inside())
    mode, written = decode((packet / rows[0]["roi"]).read_bytes())
    assert mode == "L" and np.array_equal(written, region_box())

    status, body = client.json("POST", f"/api/samples/{sealed}/seal", {**ATTEST, "attest_blinded": "yes"})
    assert status == 400 and body["error"] == ("A named person must explicitly attest independent ROI "
                                               "and blinded review")
    status, body = client.json("POST", f"/api/samples/{sealed}/seal", {**ATTEST, "reviewed_by": "  "})
    assert status == 400 and "named person" in body["error"]
    status, body = client.json("POST", f"/api/samples/{rejected}/seal", ATTEST)
    assert status == 400 and body["error"] == "Draw an independent ROI and partial human labels before sealing"

    status, summary = client.json("POST", f"/api/samples/{sealed}/seal", ATTEST)
    assert status == 200 and summary["state"] == "reviewed" and summary["sealed_files_intact"] is True
    assert summary["review"]["reviewed_by"] == "Fixture Reviewer"
    status, body = client.put_labels(sealed, labels_inside(), region_box())
    assert status == 409 and "sealed" in body["error"]
    assert client.json("POST", f"/api/samples/{sealed}/reject", {**ATTEST, "reason": "x"})[0] == 409

    # A drawn sample can be rejected; the reason is required and nothing changes without it.
    assert client.put_labels(rejected, labels_inside(), region_box())[0] == 200
    before = tree_hashes(packet)
    status, body = client.json("POST", f"/api/samples/{rejected}/reject", {**ATTEST, "reason": " "})
    assert status == 400 and "reason" in body["error"] and tree_hashes(packet) == before
    status, summary = client.json("POST", f"/api/samples/{rejected}/reject", {**ATTEST, "reason": "Lens cap on"})
    assert status == 200 and summary["state"] == "rejected"
    assert summary["progress"] == {"labelled_pixels": 0, "region_pixels": 0}
    assert (decode((packet / rows[1]["mask"]).read_bytes())[1] == 255).all()
    assert not decode((packet / rows[1]["roi"]).read_bytes())[1].any()

    status, body = client.json("GET", "/api/verify")
    assert status == 200 and body["ok"] is False and "Human approval" in body["error"]
    assert client.json("POST", f"/api/samples/{invalid}/reject", {**ATTEST, "reason": "No sky"})[0] == 200
    status, body = client.json("GET", "/api/verify")
    assert body == {"ok": True, "status": "human_adjudication_verified", "records": 3,
                    "roles": {"development": 3}}

    cli = subprocess.run([sys.executable, "-m", "ml.coc.local_data", "verify", "--root", str(packet)],
                         cwd=REPO, capture_output=True, text=True, check=False)
    assert cli.returncode == 0, cli.stderr
    assert json.loads(cli.stdout)["status"] == "human_adjudication_verified"

    final = read_rows(packet)
    assert [r["review"]["disposition"] for r in final] == ["adjudicated", "rejected", "rejected"]
    assert all(r["role"] == "development" and r["training_approved"] is False for r in final)
    assert all(r["role_frozen_before_adaptation"] is False for r in final)
    assert tree_hashes(packet / "images", packet / "inventory.csv", packet / "dataset.json", sources) == originals
    assert not list(packet.rglob("*.tmp"))


def test_reject_restores_drawn_files_when_local_data_refuses(api, packet, monkeypatch):
    client, _ = api
    sample_id = read_rows(packet)[0]["sample_id"]
    assert client.put_labels(sample_id, labels_inside(), region_box())[0] == 200
    before = tree_hashes(packet)

    def refuse(*args, **kwargs):
        raise ValueError("Refused by fixture")

    monkeypatch.setattr(local_data, "seal_review", refuse)
    status, body = client.json("POST", f"/api/samples/{sample_id}/reject", {**ATTEST, "reason": "Unusable"})
    assert status == 400 and body["error"] == "Refused by fixture"
    assert tree_hashes(packet) == before


def test_writes_need_json_or_png_content_types(api, packet):
    client, _ = api
    sample_id = read_rows(packet)[0]["sample_id"]
    status, _, body = client.request("POST", f"/api/samples/{sample_id}/seal",
                                     json.dumps(ATTEST).encode(), "text/plain")
    assert status == 415 and "application/json" in json.loads(body)["error"]
    status, _, _ = client.request("PUT", f"/api/samples/{sample_id}/mask", png(labels_inside()), "text/plain")
    assert status == 415
    assert read_rows(packet)[0]["review"]["approved"] is False
