import numpy as np
import pytest

from higgs import calibrate, fit


@pytest.mark.parametrize("kind", ["mu", "e"])
def test_the_z_weighs_what_it_should(kind):
    z = calibrate.measure(kind)
    assert z.scale_error < 0.01 and 0 < z.error < 0.1


def test_it_finds_a_higgs_hidden_in_fake_data():
    made = fit.invent(200, np.array([5.0, 3.0, 8.0]), higgs=15, higgs_mass=135)
    amount, gain = fit.scan(made.masses, made.channels)
    best = gain.argmax(1)
    assert abs(np.median(fit.MASSES[best]) - 135) <= 0.5
    assert np.median(amount[np.arange(200), best]) == pytest.approx(15, abs=2.5)


def test_it_is_not_fooled_when_there_is_no_higgs():
    made = fit.invent(300, np.array([6.0, 4.0, 9.0]))
    _, gain = fit.scan(made.masses, made.channels, [125.0])
    assert (gain[:, 0] > 9).mean() < 0.02  # 3 sigma should be rare


def test_shapes_add_up_to_one():
    s = fit.shapes()
    assert np.allclose(s.background.sum(1) * 0.1, 1) and np.allclose(s.higgs.sum(1) * 0.0005, 1)
    assert s.share.sum() == pytest.approx(1)
