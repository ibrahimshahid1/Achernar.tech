"""Offline guard for past-only cloud estimates on the public survey camera.

A diagnostic is not a weather interlock. Original RGB logits always own the
obstruction mask. History can only affect the visible sky/cloud decision.
Camera fractions use the frozen 128-grid contract. Native labels are for
pixel-level comparisons and use a separate interpolation before argmax.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math

import numpy as np
import torch
import torch.nn.functional as F

from ml.eval import coc_guarded as base, coc_integrity as integrity, coc_motion as motion
from ml.eval import coc_native, coc_pair_evidence as evidence, coc_temporal_gate
from ml.train import coc_temporal as temporal

SIZE = temporal.SIZE
MARGIN = math.log(3)  # 3:1 conditional softmax odds, not a calibrated probability

# Independent registration for this public camera. Generated from the archive
# pinned by coc_prevalence.MASKS_SHA by applying content_zones(mask) > 0.
# Hash row-major one-byte booleans on the model grid, independent of labels.
REGISTERED_AREA = {
    ("LenghuSky-8", "mask_2018-05-01-00-02-44"): "a84502058cf95cf08c746f4c3905c2deffd3368ad7f5ec2eeaf4dad7a0f0dc7a",
    ("LenghuSky-8", "mask_2018-09-27-19-19-49"): "70a9b6a75be740d9ffa4ecb981481e6d4626c892afacb08215ca68034a734a5b",
    ("LenghuSky-8", "mask_2019-04-24-15-39-36"): "6aa031343395b99c0d2cd1ead8101c4d112c70110bbbbc30fd0533d66e4e648d",
    ("LenghuSky-8", "mask_2019-06-26-18-23-18"): "92abb3eb211bacc93eafb1ecf573709ca829a913bd50ecaad7e488f062fd4a0b",
    ("LenghuSky-8", "mask_2019-07-05-11-59-14"): "ac60365a92cd26034dfb5162660d2da675a08bfe803bc9812d6ea08bb261a318",
    ("LenghuSky-8", "mask_2020-08-26-17-24-23"): "4b51513654e491b6e17b6f88e554c9d700f7c7f53a1b993c1cdd4103b5c81aa6",
    ("LenghuSky-8", "mask_2020-09-16-15-30-23"): "3c399e3dc5d3f7df7761dd7d6abace32fe7e7c737c34d34be82cdbb9369664ed",
    ("LenghuSky-8", "mask_2020-09-23-12-18-53"): "7a168e778e6f46d8880e1c16345db72f07610f4a6acf7e10c0fa6b27f852be94",
    ("LenghuSky-8", "mask_2020-10-18-14-31-56"): "1f542de1a2c0131142a18edb79cd87dc4569f2427a51f32e394be62432c677dd",
    ("LenghuSky-8", "mask_2021-05-10-14-39-39"): "31eb2bd0e1d062b2552364393244a86a99dcc3220f764a8f65eac87e1a0c1d0f",
    ("LenghuSky-8", "mask_2022-06-01-19-41-30"): "cc24ab163937c5f03579ec1d987c4f4cb5e216c1de79599bf9c7c2078c96d625",
    ("LenghuSky-8", "mask_2023-03-27-11-15-06"): "b02c6710202a5356a16dc837288a4cba879400bebb75dae115c42d2ac9605b64",
    ("LenghuSky-8", "mask_2023-09-27-18-09-48"): "071249a11b62d14983893f612c1a7627725ffff6397e0dc86157da8e9133d094",
    ("LenghuSky-8", "mask_2023-09-27-20-47-06"): "875a41beb74fefa5413134537ce5ba15033a37be05843f38ccd5cd7a65aedce1",
}


@dataclass(frozen=True)
class CameraMask:
    camera: str
    geometry: str
    active: torch.Tensor


def text_id(value):
    return isinstance(value, str) and bool(value.strip()) and value == value.strip()


def core_shift(now, prior):
    """Check for a coherent displaced core even when a fixed bezel still matches.

    A stationary or textureless core does not establish alignment. Outer
    support is required independently. This test can veto real cloud motion.
    """
    gray = (torch.stack([now, prior]) * now.new_tensor([.299, .587, .114])[None, :, None, None]).sum(1)
    high = ((gray - F.avg_pool2d(gray[:, None], 5, 1, 2)[:, 0]) * 255).clamp(-12, 12).detach().numpy()

    def tiles(image, dx, dy):
        patch = image[34-dy:94-dy, 34-dx:94-dx].reshape(3, 20, 3, 20)
        a = patch.transpose(0, 2, 1, 3).reshape(9, 400)
        return a - a.mean(-1, keepdims=True)
    a = tiles(high[0], 0, 0)
    b = np.stack([tiles(high[1], dx, dy) for dx, dy in motion.OFFSETS])
    aa, bb = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)
    r = (a*b).sum(-1) / np.maximum(aa*bb, 1.e-6)
    r[:, aa < 20] = -1.
    r[bb < 20] = -1.
    top = np.argmax(r, axis=0)
    second, first = np.partition(r, -2, axis=0)[-2:]
    valid = (first >= .60) & (first-second >= .04)
    votes = np.bincount(top[valid], minlength=len(motion.OFFSETS))
    best = int(np.argmax(votes))
    if votes[best] >= 4 and 4*votes[best] >= 3*int(valid.sum()):
        return motion.OFFSETS[best]
    return None


def smoothed_copy(now, previous):
    """Compare low frequencies after a small blur to tolerate JPEG block noise.

    Treat nearly unchanged exposures conservatively even if both are real.
    """
    delta = ((now-previous) * now.new_tensor([.299, .587, .114])[:, None, None]).sum(0)
    low = F.avg_pool2d(delta[None], 5, 1)[0, 8:-8, 8:-8] * 255
    return bool(torch.quantile((low-low.median()).abs(), .95) <= 1.5)


def _metadata(now, previous, predecessor_id):
    if not base.valid(now.rgb):
        raise ValueError("No usable current exposure")
    if previous is None:
        return "missing"
    if not isinstance(previous, base.Exposure):
        return "invalid_history"
    if not all(map(text_id, (now.identifier, previous.identifier, predecessor_id))):
        return "unverified_order"
    if not all(map(text_id, (now.camera, now.geometry, previous.camera, previous.geometry))):
        return "incompatible_camera"
    try:
        status, age = base.eligibility(now, previous, predecessor_id)
    except (ValueError, TypeError, OverflowError):
        return "incompatible_clock"
    if status != "paired":
        return status
    if age < 1.0:
        return "invalid_age"
    return "paired"


def _content(now, previous):
    duplicate = integrity.screen(now.rgb, previous.rgb)
    if duplicate:
        return duplicate
    alignment = motion.estimate(now.rgb, previous.rgb)
    if not alignment["supported"]:
        return "unverified_alignment"
    if alignment["dx"] or alignment["dy"]:
        return "misaligned"
    if smoothed_copy(now.rgb, previous.rgb):
        return "near_duplicate"
    core = core_shift(now.rgb, previous.rgb)
    if core is None:
        return "unverified_core"
    if core != (0, 0):
        return "core_misaligned"
    try:
        distance = evidence.response_distance(now.rgb, previous.rgb)
    except (FloatingPointError, np.linalg.LinAlgError):
        distance = None
    if distance is None or not math.isfinite(distance):
        return "unverified_response"
    if distance <= 1.5:
        return "response_copy"
    return "paired"


def reason(now, previous, predecessor_id):
    """Unattested diagnostic for image-only challenge runs. Never release on this alone."""
    status = _metadata(now, previous, predecessor_id)
    return _content(now, previous) if status == "paired" else status


def verified_reason(now, previous, expected, link):
    """Only an independently indexed payload can trigger a content-based veto."""
    status = _metadata(now, previous, expected)
    # Eligibility can identify an exact duplicate before the image diagnostics.
    # A forged repeat must not change the current-only release decision.
    if status not in ("paired", "duplicate"):
        return status
    if not isinstance(link, evidence.Link) or not link.matches(now, previous):
        return "unverified_payload"
    return _content(now, previous) if status == "paired" else status


def verified_area(now, roi):
    if (not isinstance(roi, CameraMask) or not text_id(roi.camera) or not text_id(roi.geometry)
            or (roi.camera, roi.geometry) != (now.camera, now.geometry)):
        return False
    a = roi.active
    return (isinstance(a, torch.Tensor) and a.device.type == "cpu" and a.dtype == torch.bool
            and a.layout == torch.strided and a.shape == (SIZE, SIZE) and bool(a.any())
            and REGISTERED_AREA.get((roi.camera, roi.geometry))
            == hashlib.sha256(a.contiguous().numpy().tobytes()).hexdigest())


def finite_logits(x, shape):
    return (isinstance(x, torch.Tensor) and x.shape == shape and x.device.type == "cpu"
            and x.dtype == torch.float32 and bool(torch.isfinite(x).all()))


def measure(original, routed, active, single=None):
    """Cloud count plus a sensitivity envelope under uncertain visible decisions.

    This interval allows every low-margin pixel to switch class. It does
    not cover confident mistakes, missing labels or obstruction mask errors.
    """
    shape = (3, SIZE, SIZE)
    if (not finite_logits(original, shape) or not finite_logits(routed, shape)
            or not isinstance(active, torch.Tensor) or active.device.type != "cpu"
            or active.dtype != torch.bool or active.shape != shape[1:] or not active.any()):
        raise ValueError("Invalid camera inputs")
    scores = original[:, active]
    visible = scores.argmax(0) != 2
    n = int(visible.sum())
    support = visible.numel()
    blocked = support - n
    result = dict(support=support, blocked=blocked, visible=n, current_cloud=None, cloud=None,
                  sensitivity=None, uncertain=None, different=None, rgb_features=None)
    if not n:
        return result
    sky = routed[:2, active][:, visible]
    chosen = sky.argmax(0)
    if single is not None and not finite_logits(single, shape):
        raise ValueError("Invalid single-frame logits")
    current = (scores if single is None else single[:, active])[:2, visible].argmax(0)
    uncertain = (sky[0]-sky[1]).abs() < MARGIN
    lo = int(chosen[~uncertain].sum())
    count = int(uncertain.sum())
    soft = scores.softmax(0)[2]
    return dict(result, cloud=int(chosen.sum()), current_cloud=int(current.sum()), uncertain=count,
                different=int((chosen != current).sum()), sensitivity=[lo/n, (lo+count)/n],
                rgb_features=[float(soft.mean()), float(torch.quantile(soft, .9)), blocked/support])


def report(view, *, review=False):
    """Return a shadow estimate or an explicit abstention. No device action."""
    reasons = []
    if view is None:
        reasons.append("missing_geometry")
    elif view["blocked"]*10 > 3*view["support"]:
        reasons.append("obstruction")
    else:
        if 4*view["uncertain"] > view["visible"]:
            reasons.append("low_margin")
        if 4*view["different"] > view["visible"]:
            reasons.append("history_disagreement")
        if review:
            reasons.append("obstruction_review")
    return dict(estimate=None if reasons else view["cloud"] / view["visible"],
                abstain=reasons, runtime_eligible=False, dev_only=True)


def summarize(now, roi, original, refined, status, single=None):
    """Return native labels and separate camera-level diagnostics."""
    if not finite_logits(original, (3, SIZE, SIZE)):
        raise ValueError("Invalid current model output")
    if status == "paired" and not finite_logits(refined, original.shape):
        status = "invalid_temporal_scores"
    available = finite_logits(single, original.shape)
    if not available:
        single = original
    if status != "paired":
        refined = single
    native = coc_native.project(original[None], (512, 512), "bilinear")[0]
    update = native if refined is original else coc_native.project(refined[None], (512, 512), "bilinear")[0]
    labels = coc_temporal_gate.route(native, update)
    view = measure(original, refined, roi.active, single) if verified_area(now, roi) else None
    method = "temporal" if status == "paired" else ("current" if available else "rgb")
    return labels, dict(history=status, method=method, camera=view, report=report(view))


def current_only(head, rgb, original):
    """The matched single-frame correction sees only the present exposure."""
    if head is None or getattr(head, "training", True) or getattr(head, "temporal", True):
        return None
    try:
        x = temporal.features(rgb, original, rgb, original, rgb.new_zeros(rgb.shape[0]))
        z = head(x.permute(0, 2, 3, 1))
        if finite_logits(z, (rgb.shape[0], SIZE, SIZE, 3)):
            return z.permute(0, 3, 1, 2)
    except (ValueError, TypeError, RuntimeError, FloatingPointError, OSError):
        pass
    return None


@torch.inference_mode()
def classify(model, head, now, roi, previous=None, *, predecessor_id=None, current_head=None, link=None):
    """Use current RGB whenever a predecessor or the temporal model is unusable."""
    if model.training or not base.valid(now.rgb):
        raise ValueError("Expected evaluation-mode RGB model and normalized current image")
    rgb = now.rgb[None]
    original = model(rgb)
    if not finite_logits(original, rgb.shape):
        raise ValueError("Invalid current model output")
    status = verified_reason(now, previous, predecessor_id, link)
    if status == "paired" and not verified_area(now, roi):
        status = "unverified_geometry"
    refined = None
    if status == "paired":
        if head is None or getattr(head, "training", True) or not getattr(head, "temporal", False):
            status = "unavailable_head"
        else:
            try:
                prior = previous.rgb[None]
                previous_scores = model(prior)
                if not finite_logits(previous_scores, original.shape):
                    status = "invalid_history_scores"
                else:
                    seconds = (now.captured - previous.captured).total_seconds()
                    x = temporal.features(rgb, original, prior, previous_scores, rgb.new_tensor([seconds]))
                    z = head(x.permute(0, 2, 3, 1))
                    if finite_logits(z, (1, SIZE, SIZE, 3)):
                        refined = z.permute(0, 3, 1, 2)[0]
                    else:
                        status = "invalid_temporal_scores"
            except (ValueError, TypeError, RuntimeError, FloatingPointError, OSError):
                status = "history_inference_failed"
    single = current_only(current_head, rgb, original)
    return summarize(now, roi, original[0], refined, status, None if single is None else single[0])
