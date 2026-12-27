"""The tracking branch must only see the images available at decision time."""

import math

import numpy as np
import pytest

from ml.eval.bge import tracked_prefix as online


def stream(optimum=9900, *, end=51):
    for i in range(end):
        x = 9600 + 50 * (i // 3)
        width = None if optimum is None else math.hypot(1, (x - optimum) / 52)
        yield dict(position=x, hfr=width, star_count=0 if width is None else 6), i, {}
    raise RuntimeError("Consumed a future exposure")


def test_new_prefix_track_and_no_future_pixels(monkeypatch):
    events = []

    def widths(items):
        assert [x for _, x, _ in items] == list(range(len(items)))
        events.append(len(items))
        return [r for r, _, _ in list_rows[: len(items)]]

    list_rows = list(nextrow for _, nextrow in zip(range(51), stream()))
    monkeypatch.setattr(online, "register", widths)
    stop, _ = online.decide(10000, stream(None))
    assert stop["source"] == "tracking" and stop["position"] == 9900 and stop["frames"] < 51
    assert events == list(range(18, stop["frames"] + 1, 3))
    assert online.decide(10000, stream(None, end=stop["frames"]))[0] == stop
    assert online.decide(10000, stream())[0]["source"] == "single"


def test_conflicting_widths_block_a_tracked_decision(monkeypatch):
    # Require the same candidate twice. Supply just one qualifying raw
    # candidate on every other prefix and contradict tracking each time.
    def candidate(rows):
        if rows[0]["star_count"] == 6:
            return None if len(rows) % 6 else dict(optimum=9800, positions=8, flanks=4, best_position=9800)
        return dict(optimum=9910, positions=8, flanks=4, best_position=9910)

    monkeypatch.setattr(online.raw, "candidate", candidate)
    monkeypatch.setattr(online, "register", lambda items: [dict(r, star_count=7) for r, _, _ in items])
    assert online.decide(10000, stream())[0] is None
    with pytest.raises(ValueError, match="station"):
        online.decide(10000, [])
    with pytest.raises(ValueError, match="start"):
        online.decide(1, stream())


def test_pipeline_propagates_saturated_mask_and_only_the_acquired_stack(monkeypatch):
    seen = []

    def measure(pixels, masks, *, registered):
        seen.extend(map(int, pixels))
        assert registered and len(masks) == len(pixels)
        return dict(frames=[dict(hfr=None, star_count=0) for _ in pixels])

    monkeypatch.setattr(online.recovery_width, "measure_stage", measure)
    stop, events = online.decide(10000, stream(None))
    assert stop is None and [r["station"] for r in events] == list(range(6, 17))
    assert max(seen) == 47

    class Frame:
        image = np.array([[1.0, 2.0], [3.0, 4.0]])
        metadata = {"saturation_adu": 3}
        masks = {"bad": np.eye(2, dtype=bool)}

        def input_hashes(self):
            return dict(hash="ok")

    class Scene:
        def render(self, name, event):
            assert name == "a"
            return Frame(), None

    row = dict(
        wide=dict(
            raw_widths=[dict(frame_id="a", position=20, hfr=1.0, star_count=3)],
            captures={"a": dict(commanded=20, hashes=dict(hash="ok"))},
        )
    )
    [(record, _, masks)] = list(online.observations(row, Scene()))
    assert "frame_id" not in record
    assert masks["saturated"].tolist() == [[False, False], [True, True]]
    row["wide"]["captures"]["a"]["hashes"] = {}
    with pytest.raises(ValueError, match="regeneration"):
        list(online.observations(row, Scene()))
