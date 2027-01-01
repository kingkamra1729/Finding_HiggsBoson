"""Turns the energy and momentum of four particles into the numbers that tell a Higgs from ordinary collisions.

Every array of particles is (events, 4 particles, 4 numbers), and the 4 numbers are energy, px, py and pz in GeV. The particles
are always in the same order: the negative and positive lepton of the first Z, then the negative and positive of the second.
"""

import numpy as np

Z_MASS = 91.19  # GeV
NAMES = ("mass", "z1", "z2", "pt", "rapidity", "star", "cos1", "cos2", "phi", "phi1")


def four_vectors(pt: np.ndarray, eta: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """Detectors measure momentum across the beam, and two angles. Electrons and muons are light enough to call massless."""
    return np.stack([pt * np.cosh(eta), pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)], -1)


def mass(vectors: np.ndarray) -> np.ndarray:
    """Einstein's formula with the motion taken out: m² = E² - p²."""
    return np.sqrt(np.maximum(vectors[..., 0] ** 2 - (vectors[..., 1:] ** 2).sum(-1), 0))


def pair_up(four: np.ndarray, charge: np.ndarray, kind: np.ndarray) -> np.ndarray:
    """Put the particles in order. A Z makes a matching pair, so of every way to pair them, take the closest to a real Z."""
    order = np.argsort(charge, axis=1, kind="stable")  # the two negatives, then the two positives
    four, kind = np.take_along_axis(four, order[..., None], 1), np.take_along_axis(kind, order, 1)
    ways = ([0, 2, 1, 3], [1, 3, 0, 2], [0, 3, 1, 2], [1, 2, 0, 3])
    options = np.stack([four[:, way] for way in ways])
    matching = np.stack([(kind[:, w[0]] == kind[:, w[1]]) & (kind[:, w[2]] == kind[:, w[3]]) for w in ways])
    miss = np.where(matching, abs(mass(options[:, :, 0] + options[:, :, 1]) - Z_MASS), np.inf)
    return options[miss.argmin(0), np.arange(len(four))]


def rest_frame(vectors: np.ndarray, of: np.ndarray) -> np.ndarray:
    """The same particles, seen by someone riding along with `of`."""
    speed = of[..., 1:] / of[..., :1]
    v2 = (speed**2).sum(-1, keepdims=True)
    gamma = 1 / np.sqrt(1 - v2)
    energy, p = vectors[..., :1], vectors[..., 1:]
    along = (speed * p).sum(-1, keepdims=True)
    stretch = np.divide(gamma - 1, v2, out=np.full_like(v2, 0.5), where=v2 > 1e-12)
    return np.concatenate([gamma * (energy - along), p + (stretch * along - gamma * energy) * speed], -1)


def _dot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a * b).sum(-1)


def _unit(a: np.ndarray) -> np.ndarray:
    return a / np.linalg.norm(a, axis=-1, keepdims=True)


def _helicity(lepton: np.ndarray, z: np.ndarray, other: np.ndarray) -> np.ndarray:
    """The angle a lepton leaves at, measured by someone riding along with its Z."""
    return -_dot(_unit(rest_frame(lepton, z)[..., 1:]), _unit(rest_frame(other, z)[..., 1:]))


def describe(four: np.ndarray) -> dict[str, np.ndarray]:
    """Ten numbers per event: the masses, how the whole thing moved, and the five angles of the decay."""
    whole = four.sum(1)
    still = rest_frame(four, whole[:, None])
    z1, z2 = still[:, 0] + still[:, 1], still[:, 2] + still[:, 3]
    way, beam = _unit(z1[:, 1:]), np.array([0.0, 0.0, 1.0])
    plane1 = _unit(np.cross(still[:, 0, 1:], still[:, 1, 1:]))
    plane2 = _unit(np.cross(still[:, 2, 1:], still[:, 3, 1:]))
    plane0 = _unit(np.cross(beam, way))
    turn = lambda a, b, cos: np.sign(_dot(way, np.cross(a, b))) * np.arccos(np.clip(cos, -1, 1))
    return {
        "mass": mass(whole),
        "z1": mass(four[:, 0] + four[:, 1]),
        "z2": mass(four[:, 2] + four[:, 3]),
        "pt": np.hypot(whole[:, 1], whole[:, 2]),
        "rapidity": np.arctanh(whole[:, 3] / whole[:, 0]),
        "star": way[:, 2],
        "cos1": _helicity(still[:, 0], z1, z2),
        "cos2": _helicity(still[:, 2], z2, z1),
        "phi": turn(plane1, plane2, -_dot(plane1, plane2)),
        "phi1": turn(plane1, plane0, _dot(plane1, plane0)),
    }
