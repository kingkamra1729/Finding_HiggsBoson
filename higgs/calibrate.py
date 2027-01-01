"""python -m higgs.calibrate: weigh the Z boson first, to check the method and the detector.

The Z's mass is known incredibly well, 91.1876 GeV. Any difference between that and what we measure tells us how far off the
detector's sense of scale could be, and so how much to trust our Higgs mass.
"""

from dataclasses import dataclass
from functools import cache

import numpy as np
from scipy.optimize import minimize
from scipy.special import voigt_profile

from .data import pairs

TRUE_MASS, TRUE_WIDTH = 91.1876, 2.4952  # GeV, from the Particle Data Group
EDGES = np.arange(84, 98.01, 0.25)


@dataclass(frozen=True)
class Peak:
    mass: float
    error: float
    blur: float  # GeV added by the detector
    pairs: int
    counts: np.ndarray
    curve: np.ndarray

    @property
    def scale_error(self) -> float:
        """How far off the detector's scale is, as a share."""
        return abs(self.mass / TRUE_MASS - 1)


def curve(numbers: np.ndarray) -> np.ndarray:
    """Expected pairs per bin: a Z, blurred by the detector, on a gently sloping background."""
    mass, log_blur, log_signal, log_flat, slope = numbers
    middle = (EDGES[1:] + EDGES[:-1]) / 2
    peak = voigt_profile(middle - mass, np.exp(log_blur), TRUE_WIDTH / 2)
    return np.exp(log_signal) * peak * 0.25 + np.exp(np.clip(log_flat, -5, 20) + slope * (middle - 91) / 10)


def _lowest(function, start: np.ndarray):
    """Nelder-Mead can stop early, so start it again from where it stopped until it stops improving."""
    found = minimize(function, start, method="Nelder-Mead", options={"maxiter": 5000, "maxfev": 5000})
    while True:
        again = minimize(function, found.x, method="Nelder-Mead", options={"maxiter": 5000, "maxfev": 5000})
        if again.fun > found.fun - 1e-3:
            return again
        found = again


@cache
def measure(kind: str) -> Peak:
    counts = np.histogram(pairs(kind), EDGES)[0]
    unlikely = lambda n: (curve(n) - counts * np.log(curve(n))).sum()
    start = np.array([91.0, np.log(1.5), np.log(counts.sum()), np.log(counts.min() / 2 + 1), 0.0])
    best = _lowest(unlikely, start)
    # Nudge the mass, refit everything else, and see how much worse it gets. A sharp rise means we're sure of the mass
    nudge, mass = 0.1, best.x[0]
    worse = [_lowest(lambda n, m=m: unlikely(np.append(m, n)), best.x[1:]).fun for m in (mass - nudge, mass + nudge)]
    error = nudge / np.sqrt(sum(worse) - 2 * best.fun)
    return Peak(mass, float(error), float(np.exp(best.x[1])), int(counts.sum()), counts, curve(best.x))


def main() -> None:
    for kind, name in (("mu", "muons"), ("e", "electrons")):
        z = measure(kind)
        print(f"Z from {z.pairs:,} pairs of {name}: {z.mass:.2f} +/- {z.error:.2f} GeV. True value {TRUE_MASS:.2f}")
        print(f"  detector blur {z.blur:.2f} GeV, scale off by {z.scale_error:.2%}")


if __name__ == "__main__":
    main()
