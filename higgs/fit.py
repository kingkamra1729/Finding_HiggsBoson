"""The fit: what mix of Higgs and background best explains a set of events?

Uses the exact mass of every event instead of sorting them into bins. The amount of background isn't assumed. It's fitted at the
same time, separately for each kind of event, so not knowing it exactly is already counted in the answer.
"""

from dataclasses import dataclass
from functools import cache

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .data import CHANNELS, histograms, real, simulation

WINDOW = (105.0, 160.0)  # GeV. Above the Z and below where pairs of Zs take over
MASSES = np.arange(110, 150.1, 0.5)
SIMULATED_MASS = 125.0  # the Higgs mass CMS used in its simulation
RATIO = np.arange(0.6, 1.4, 0.0005)
GRID = np.arange(*WINDOW, 0.1) + 0.05


@dataclass(frozen=True)
class Shapes:
    higgs: np.ndarray  # (3 channels, RATIO): where a Higgs's events land, as a share of its real mass
    share: np.ndarray  # how the detected Higgs events split between the channels
    background: np.ndarray  # (3 channels, GRID)


@cache
def shapes(flat: bool = False) -> Shapes:
    """Read off CMS's simulation, so electrons are blurrier than muons because the detector really is worse at them."""
    table, counts = simulation(), histograms()
    table = table[table["truth"] == "higgs"]
    higgs, share, background = [], [], []
    for channel in CHANNELS:
        found = table.loc[table["channel"] == channel, "mass"] / SIMULATED_MASS
        line = gaussian_filter1d(np.histogram(found, np.append(RATIO, 1.4) - 0.00025)[0].astype(float), 4)
        higgs.append(line / line.sum() / 0.0005)
        share.append(len(found))
        middle = (counts["edges"][1:] + counts["edges"][:-1]) / 2
        smooth = gaussian_filter1d(counts[f"background_{channel}"].astype(float), 3)
        line = np.ones_like(GRID) if flat else np.interp(GRID, middle, smooth)
        background.append(line / line.sum() / 0.1)
    return Shapes(np.array(higgs), np.array(share) / sum(share), np.array(background))


def higgs_chance(masses: np.ndarray, channels: np.ndarray, higgs_mass: np.ndarray, flat: bool = False) -> np.ndarray:
    """How likely a Higgs of each mass is to land on each event. Adds a last axis for the Higgs masses."""
    s, out = shapes(flat), np.zeros((*masses.shape, len(higgs_mass)))
    for c in range(len(CHANNELS)):
        at = channels == c
        ratio = masses[at][:, None] / higgs_mass
        out[at] = s.share[c] * np.interp(ratio, RATIO, s.higgs[c]) / higgs_mass
    return out


def background_chance(masses: np.ndarray, channels: np.ndarray, flat: bool = False) -> np.ndarray:
    s, out = shapes(flat), np.zeros(masses.shape)
    for c in range(len(CHANNELS)):
        out[channels == c] = np.interp(masses[channels == c], GRID, s.background[c])
    return out


def fit(higgs: np.ndarray, background: np.ndarray, channels: np.ndarray, rounds: int = 60) -> tuple[np.ndarray, np.ndarray]:
    """The best number of Higgs events, and how much better that fits than none (sigma squared).

    higgs: (experiments, events, masses to try). background, channels: (experiments, events), channel -1 for no event.
    Goes round in circles: guess how likely each event is to be a Higgs, count them up, and use that for a better guess.
    Each round fits at least as well as the last. This is called expectation maximisation.
    """
    event = channels >= 0
    member = np.stack([channels == c for c in range(len(CHANNELS))], 1).astype(float)  # (experiments, channels, events)
    where, background = np.maximum(channels, 0)[..., None], np.where(event, background, 1.0)[..., None]
    higgs, totals = higgs * event[..., None], member.sum(2, keepdims=True)
    amount, others = np.full((len(higgs), 1, higgs.shape[2]), 5.0), np.repeat(totals, higgs.shape[2], 2)
    for turn in range(rounds + 1):
        a, b = amount * higgs, np.take_along_axis(others, where, 1) * background
        if turn == rounds:
            break
        chance = a / np.maximum(a + b, 1e-300)
        amount, others = chance.sum(1, keepdims=True), totals - member @ chance
    plain = np.take_along_axis(totals, where, 1) * background
    better = np.log(np.where(event[..., None], (a + b) / np.maximum(plain, 1e-300), 1.0))
    return amount[:, 0], np.maximum(2 * better.sum(1), 0)


def observed() -> tuple[np.ndarray, np.ndarray]:
    """(mass, channel number) of the real events inside the window."""
    table = real()
    table = table[table["mass"].between(*WINDOW)]
    return table["mass"].to_numpy(), table["channel"].map(CHANNELS.index).to_numpy()


@dataclass(frozen=True)
class Experiments:
    masses: np.ndarray  # (experiments, events)
    channels: np.ndarray  # -1 where there's no event
    is_higgs: np.ndarray


def invent(count: int, background: np.ndarray, higgs: float = 0.0, higgs_mass: float = 125.0, seed: int = 0) -> Experiments:
    """Made-up experiments with this much background in each channel, and this many Higgs events (none, usually)."""
    rng, s = np.random.default_rng(seed), shapes()
    means = np.append(background, higgs * s.share)
    numbers = rng.poisson(means, (count, 6))
    size = numbers.sum(1).max()
    kind = np.stack([np.append(np.repeat(np.arange(6), n), np.full(size - n.sum(), -1)) for n in numbers])
    masses, luck = np.full(kind.shape, WINDOW[0]), rng.uniform(size=kind.shape)
    for c in range(3):
        for k, line, grid in ((c, s.background[c], GRID), (c + 3, s.higgs[c], RATIO * higgs_mass)):
            ladder = np.cumsum(line)
            masses[kind == k] = np.interp(luck[kind == k] * ladder[-1], ladder, grid)
    inside = (masses > WINDOW[0]) & (masses < WINDOW[1]) & (kind >= 0)
    return Experiments(masses, np.where(inside, kind % 3, -1), inside & (kind >= 3))


def scan(masses, channels, tries=MASSES, extra=None, flat: bool = False, batch: int = 200, rounds: int = 60):
    """Fit a Higgs of every mass in `tries` to every experiment. Returns the amounts and the gains.

    `extra` is anything else known about each event: how likely it is for a Higgs, and how likely for background.
    """
    found = []
    for i in range(0, len(masses), batch):
        m, c = masses[i : i + batch], channels[i : i + batch]
        a, b = higgs_chance(m, c, np.asarray(tries, float), flat), background_chance(m, c, flat)
        if extra is not None:
            a, b = a * extra[0][i : i + batch][..., None], b * extra[1][i : i + batch]
        found.append(fit(a, b, c, rounds))
    return tuple(np.concatenate(x) for x in zip(*found, strict=True))
