import numpy as np

from higgs import learn, measure
from higgs.data import real, simulation


def test_the_real_higgs_is_near_125():
    m = measure.measure(machine=True)
    assert 124 < m.mass < 126 and m.low < m.mass < m.high
    assert 2.8 < m.sigma < 3.8


def test_the_machine_helps_on_made_up_data():
    """The reason to use it has to come from here, not from liking the answer it gives on the real events."""
    plain, helped = measure.with_a_higgs(600)
    assert np.median(helped) > np.median(plain) + 0.2


def test_real_background_scores_like_simulated_background():
    """Checked away from the Higgs, where there's nothing but background."""
    away = lambda table: table[table["mass"].between(105, 118) | table["mass"].between(132, 160)]
    simulated = simulation()
    fake = learn.score(away(simulated[simulated["truth"] == "background"]))
    true = learn.score(away(real()))
    assert abs(true.mean() - fake.mean()) < 3 * fake.std() / len(true) ** 0.5
