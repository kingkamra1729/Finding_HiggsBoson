import numpy as np
import pandas as pd
import pytest

from higgs import data
from higgs.kinematics import describe, four_vectors, mass, pair_up, rest_frame


def some_particles(count: int = 200) -> np.ndarray:
    rng = np.random.default_rng(0)
    return four_vectors(rng.uniform(5, 80, (count, 4)), rng.uniform(-2, 2, (count, 4)), rng.uniform(-3, 3, (count, 4)))


def test_two_back_to_back_muons_weigh_what_they_should():
    pair = four_vectors(np.array([45.0, 45.0]), np.zeros(2), np.array([0, np.pi]))
    assert mass(pair.sum(0)) == pytest.approx(90)


def test_in_its_own_frame_nothing_moves():
    four = some_particles()
    still = rest_frame(four, four.sum(1)[:, None]).sum(1)
    assert np.allclose(still[:, 1:], 0, atol=1e-8) and np.allclose(still[:, 0], mass(four.sum(1)))


def test_speed_along_the_beam_changes_nothing_but_rapidity():
    """Einstein: the mass and the angles of the decay can't depend on how fast the whole thing was going."""
    four = some_particles()
    moving = np.broadcast_to([1.25, 0, 0, 0.75], four.shape)
    a, b = describe(four), describe(rest_frame(four, moving))
    assert all(np.allclose(a[name], b[name], atol=1e-6) for name in ("mass", "z1", "z2", "pt", "cos1", "cos2", "phi"))
    assert np.allclose(a["rapidity"] - b["rapidity"], np.log(2))


def test_angles_are_angles():
    found = describe(some_particles())
    assert all((abs(found[name]) <= 1).all() for name in ("star", "cos1", "cos2"))
    assert all((abs(found[name]) <= np.pi).all() for name in ("phi", "phi1"))


def test_pairs_never_mix_electrons_with_muons():
    four = some_particles(1)
    paired = pair_up(four, np.array([[-1, -1, 1, 1]]), np.array([[11, 13, 13, 11]]))[0]
    assert {tuple(p) for p in paired[:2]} in ({tuple(four[0, 0]), tuple(four[0, 3])}, {tuple(four[0, 1]), tuple(four[0, 2])})


def test_we_agree_with_cms_about_every_event():
    """CMS worked out the three masses too. Ours are made from scratch, and should match."""
    theirs = pd.concat([pd.read_csv(data.FOLDER / f"{c}_{y}.csv") for c in data.CHANNELS for y in (2011, 2012)])
    ours = data.real()
    assert len(ours) == 278
    for mine, column in (("mass", "M"), ("z1", "mZ1"), ("z2", "mZ2")):
        assert np.allclose(ours[mine], theirs[column], atol=0.02)
