"""python -m higgs.measure: weigh the Higgs, and work out how likely it is that the bump is just luck.

Does everything twice: once with only the mass of each event, and once with the machine's score as well.
"""

from dataclasses import dataclass
from functools import cache

import numpy as np
from joblib import Parallel, delayed

from .calibrate import measure as weigh_z
from .data import CHANNELS, real
from .fit import MASSES, WINDOW, Experiments, invent, scan, shapes
from .learn import give_scores, score, score_chance

KNOWN = 125.0  # GeV, the mass in CMS's simulation
# The textbook says 1, but with so few events that only holds the true mass 60% of the time. Here 1.4 holds it 68%
DROP = 1.4
FINE = np.arange(110, 150.01, 0.1)


@dataclass(frozen=True)
class Measurement:
    gain: np.ndarray  # for each mass in FINE, how much better the fit is than with no Higgs (sigma squared)
    mass: float
    low: float  # the 68% range
    high: float
    scale: float  # GeV the detector's scale could be off by, from weighing the Z
    shape: float  # GeV the answer moves if the background is flat instead
    events: float
    sigma: float
    at_known: float  # sigma at 125 GeV


@cache
def observed() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(mass, channel number, score) of the real events inside the window."""
    table = real()
    table = table[table["mass"].between(*WINDOW)]
    return table["mass"].to_numpy(), table["channel"].map(CHANNELS.index).to_numpy(), score(table)


@cache
def measure(machine: bool) -> Measurement:
    masses, channels, scores = (x[None] for x in observed())
    extra = score_chance(scores, masses) if machine else None
    (amount,), (gain,) = scan(masses, channels, FINE, extra, rounds=300)
    best = gain.argmax()
    near = FINE[(gain > gain[best] - DROP) & (abs(FINE - FINE[best]) < 5)]
    flat = FINE[scan(masses, channels, FINE, extra, flat=True, rounds=300)[1][0].argmax()]
    scale = max(weigh_z(kind).scale_error for kind in ("mu", "e")) * FINE[best]
    known = gain[abs(FINE - KNOWN).argmin()] ** 0.5
    return Measurement(
        gain, FINE[best], near.min(), near.max(), scale, abs(flat - FINE[best]), amount[best], gain[best] ** 0.5, known
    )


def _gains(made: Experiments, tries, machine: bool, seed: int) -> np.ndarray:
    """Fit made-up experiments, sharing the work between every core but one."""
    extra = score_chance(give_scores(made, seed), made.masses) if machine else None
    parts = [slice(i, i + 200) for i in range(0, len(made.masses), 200)]
    jobs = [(made.masses[p], made.channels[p], tries, extra and (extra[0][p], extra[1][p])) for p in parts]
    return np.concatenate([gain for _, gain in Parallel(n_jobs=-2)(delayed(scan)(*job) for job in jobs)])


@cache
def luck(machine: bool, experiments: int = 10_000) -> np.ndarray:
    """The best bump, at any mass, in each of these experiments with no Higgs."""
    background = np.bincount(observed()[1], minlength=3).astype(float)
    return _gains(invent(experiments, background), MASSES, machine, 0).max(1) ** 0.5


@cache
def with_a_higgs(experiments: int = 2000) -> tuple[np.ndarray, np.ndarray]:
    """Sigma at 125 GeV in experiments that do have a Higgs, without and with the machine.

    This is how to tell whether the machine is worth using: on made-up data, not by which answer looks better.
    """
    masses, channels, _ = observed()
    higgs = scan(masses[None], channels[None], [KNOWN], rounds=300)[0][0, 0]
    background = np.maximum(np.bincount(channels, minlength=3) - higgs * shapes().share, 0.1)
    made = invent(experiments, background, higgs, seed=99)
    return tuple(_gains(made, [KNOWN], machine, 99)[:, 0] ** 0.5 for machine in (False, True))


def main() -> None:
    plain, helped = (np.median(x) for x in with_a_higgs())
    for machine, expected in ((False, plain), (True, helped)):
        m, best = measure(machine), luck(machine)
        print("mass and machine score" if machine else "mass only")
        print(f"  best fit:    {m.mass:.1f} GeV, 68% range {m.low:.1f} to {m.high:.1f}")
        print(f"               detector scale +/- {m.scale:.1f}, background shape +/- {m.shape:.1f}")
        print(f"               {m.events:.1f} Higgs events, {m.sigma:.1f} sigma")
        print(f"  at 125 GeV:  {m.at_known:.1f} sigma. Typical for a real Higgs: {expected:.1f}")
        print(f"  just luck?   {(best >= m.sigma).mean():.2%} of {len(best):,} experiments with no Higgs did this well")


if __name__ == "__main__":
    main()
