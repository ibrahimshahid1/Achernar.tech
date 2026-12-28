import hashlib
import io

import numpy as np
from PIL import Image
import pytest

from ml.eval import coc_review_bundle as review


def test_ordered_frame_is_bound_to_exact_jpeg():
    stream = io.BytesIO()
    Image.new("RGB", (512, 512), (4, 7, 21)).save(stream, "JPEG")
    data = stream.getvalue()
    pair = dict(previous_id="2020-01-01-22-12-05", mask_id="m", seconds=97,
                sha256=hashlib.sha256(data).hexdigest())
    name = "2020-01-01-22-13-42"
    assert review.link(name, pair, data) == 97
    for bad in (dict(pair, seconds=98), dict(pair, mask_id=""), dict(pair, previous_id=name),
                dict(pair, sha256="other"), dict(pair, previous_id="2020-01-01-22-15-19")):
        with pytest.raises(ValueError):
            review.link(name, bad, data)
    with pytest.raises(ValueError):
        review.link("2020-01-02-00-00-06", dict(pair, previous_id="2020-01-01-23-58-29"), data)


def test_screened_copy_requires_class_support_and_both_passes():
    a = np.array([0, 0, 1, 2, 1, 255, 0], dtype=np.uint8)
    b = np.array([0, 1, 1, 2, 255, 1, 255], dtype=np.uint8)
    cm = np.eye(3, 4, dtype=int)*37
    cm[:, 3] = 123
    partial = cm.copy()
    partial[2, 2] = 0
    assert review.screened(a, b, [cm, partial]).tolist() == [0, 255, 1, 255, 255, 255, 255]
    assert review.screened(a, b, [partial, cm]).tolist() == [0, 255, 1, 255, 255, 255, 255]
    assert (review.screened(a, b, [cm, cm*0]) == 255).all()
    partial[1, 0] = 1
    assert (review.screened(a, b, [partial, cm]) == 255).all()
    with pytest.raises(ValueError):
        review.screened(a, b, [cm, -cm])
