"""python -m higgs.learn: teach a machine to tell a Higgs from background, then check honestly whether it helps.

A Higgs has no spin, so the four particles fly out at different angles than they do in ordinary collisions. The machine learns
that from CMS's simulation, where the answer is known. It's never told the mass, so it can't cheat by just picking events at
125 GeV. It only learns from events it isn't then tested on.
"""

from functools import cache

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import simulation
from .fit import WINDOW, Experiments

# Only how it fell apart. How fast the whole thing was moving would help too, but that leans on how well the simulation gets
# the making of a Higgs right, and real events match it less well there. See EXPLANATION.md
FEATURES = ["z1", "z2", "star", "cos1", "cos2", "phi", "phi1"]
NEAR = (118.0, 132.0)  # learn from background close to the Higgs, or it would learn the mass in disguise
BINS = np.linspace(0, 1, 13)
SLICES = np.linspace(*WINDOW, 6)  # background looks different at different masses


def trees() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=250,
        max_leaf_nodes=15,
        min_samples_leaf=100,
        class_weight="balanced",
        random_state=0,
    )


def straight_line():
    return make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced"))


@cache
def lessons() -> tuple[pd.DataFrame, np.ndarray]:
    table = simulation()
    table = table[table["mass"].between(*NEAR)].sample(frac=1, random_state=0).reset_index(drop=True)
    return table, (table["truth"] == "higgs").to_numpy()


@cache
def exam(make=trees) -> np.ndarray:
    """Every simulated event's score, from a model that never saw that event."""
    table, truth = lessons()
    folds = StratifiedKFold(5, shuffle=True, random_state=0)
    return cross_val_predict(make(), table[FEATURES], truth, cv=folds, method="predict_proba")[:, 1]


@cache
def trained() -> HistGradientBoostingClassifier:
    table, truth = lessons()
    return trees().fit(table[FEATURES], truth)


def score(table: pd.DataFrame) -> np.ndarray:
    return trained().predict_proba(table[FEATURES])[:, 1]


@cache
def score_shapes() -> tuple[np.ndarray, np.ndarray]:
    """How scores spread out for Higgs events (bins), and for background at different masses (slices, bins)."""
    table, truth = lessons()
    higgs = np.histogram(exam()[truth], BINS)[0] + 1.0
    everything = simulation()
    others = everything[(everything["truth"] == "background") & ~everything["mass"].between(*NEAR)]
    known = table[~truth]
    masses = np.concatenate([others["mass"], known["mass"]])
    scores = np.concatenate([score(others), exam()[~truth]])
    background = np.histogram2d(masses, scores, (SLICES, BINS))[0] + 1.0
    width = BINS[1] - BINS[0]
    return higgs / higgs.sum() / width, background / background.sum(1, keepdims=True) / width


def score_chance(scores: np.ndarray, masses: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    higgs, background = score_shapes()
    column = np.clip(np.digitize(scores, BINS) - 1, 0, len(BINS) - 2)
    row = np.clip(np.digitize(masses, SLICES) - 1, 0, len(SLICES) - 2)
    return higgs[column], background[row, column]


def give_scores(made: Experiments, seed: int = 0) -> np.ndarray:
    """Scores for made-up events, drawn from the spread for whichever kind each one really is."""
    higgs, background = score_shapes()
    row = np.clip(np.digitize(made.masses, SLICES) - 1, 0, len(SLICES) - 2)
    ladder = np.where(made.is_higgs[..., None], higgs, background[row]).cumsum(-1)
    dice = np.random.default_rng(seed).uniform(size=(*made.masses.shape, 1))
    return (BINS[:-1] + BINS[1:])[(ladder < dice * ladder[..., -1:]).sum(-1)] / 2


def ranking() -> dict[str, float]:
    """How often a Higgs event scores above a background one, for simulated events each model never saw. 0.5 is guessing."""
    table, truth = lessons()
    single = {f: roc_auc_score(truth, table[f]) for f in FEATURES}
    return {
        "boosted trees": roc_auc_score(truth, exam()),
        "straight line": roc_auc_score(truth, exam(straight_line)),
        "best single number": max(max(s, 1 - s) for s in single.values()),
    }


def main() -> None:
    _, truth = lessons()
    print(f"learned from {truth.sum():,} Higgs events and {(~truth).sum():,} background ones, all simulated")
    print("how often it ranks a Higgs above background (50% is guessing):")
    for name, share in ranking().items():
        print(f"  {name}: {share:.1%}")


if __name__ == "__main__":
    main()
