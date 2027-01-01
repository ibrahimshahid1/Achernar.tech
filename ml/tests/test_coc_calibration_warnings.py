from fractions import Fraction

import pytest

from ml.eval import coc_calibration_warnings as warnings


def test_margin_states_preserve_strict_boundary():
    bounded = dict(cloud=2, visible=8, blocked=1, support=9, different=0, uncertain=3, sensitivity=[1, 4])
    temp = dict(bounded, uncertain=2, sensitivity=[1, 3])
    states = warnings.margin_states(bounded, temp)
    assert states["bounded_warning"]
    assert not states["temperature_warning"]
    assert states["bounded_sensitivity"] == [1, 4]
    assert states["temperature_sensitivity"] == [1, 3]
    with pytest.raises(ValueError, match="hard prediction"):
        warnings.margin_states(bounded, dict(temp, cloud=3))
    with pytest.raises(ValueError, match="support availability"):
        warnings.margin_states(bounded, None)


def test_preserved_veto_requires_every_seed_to_clear():
    value = Fraction(1, 4)
    passed = dict(bounded_warning=False)
    vetoed = dict(bounded_warning=True)
    assert warnings.allowed_with_raw_veto(value, [passed, vetoed, passed]) is None
    assert warnings.allowed_with_raw_veto(value, [passed, passed, passed]) == value
    assert warnings.allowed_with_raw_veto(None, [passed, passed, passed]) is None
    with pytest.raises(ValueError, match="incomplete margin evidence"):
        warnings.allowed_with_raw_veto(value, [passed, None, passed])


@pytest.mark.parametrize(("low", "visible"), ((-1, 4), (5, 4), (0, 0)))
def test_rejects_invalid_margin_support(low, visible):
    with pytest.raises(ValueError, match="Invalid low-margin"):
        warnings.warned(low, visible)
