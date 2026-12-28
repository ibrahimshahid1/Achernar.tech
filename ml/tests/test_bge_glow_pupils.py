import numpy as np

from ml.eval.bge import glow_pupils, pupil_search, scenarios


def test_faint_ring_requires_peers_and_cannot_use_masked_sectors():
    rng = np.random.default_rng(28302)
    shape = 384, 448
    psf = scenarios._pupil_psf(31, .30, 1.4, 4, .011, .21, .16, .4, (.5, -.25))
    entries = [(x, y, flux, psf) for x, y, flux in [(72, 80, 4e5), (219, 83, 3e5), (372, 90, 3.5e5),
                                                    (131, 250, 55000)]]
    stars, _ = scenarios.add_stars(shape, entries)
    image = 1000 + stars + rng.normal(0, 10, shape).astype(np.float32)
    clear = np.zeros(shape, dtype=bool)
    original, _ = pupil_search.detect(image, clear)
    assert len(original) == 3

    extended, proposals = glow_pupils.recover(image, clear, original)
    assert extended[: len(original)] == original
    assert proposals >= 1
    assert len(extended) == 4
    assert np.hypot(extended[-1]["x"] - 131, extended[-1]["y"] - 250) < 1.5
    assert extended[-1]["method"] == "coherent_peer_radius"

    hidden = clear.copy()
    hidden[230:265, 144:153] = True
    assert glow_pupils.recover(image, hidden, original)[0] == original
    assert glow_pupils.recover(image, clear, original[:2]) == (original[:2], 0)


def test_duplicate_positions_keep_original_measurements():
    original = dict(x=50.0, y=70.0, r=30.0, hfr_px=23.0)
    duplicate = dict(original, x=51.2, hfr_px=22.0)
    distinct = dict(duplicate, x=110.0)
    result = glow_pupils.supplement([original], [duplicate, distinct])
    assert result == [original, distinct]
    assert result[0] is original
