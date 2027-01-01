"""python -m higgs.demo: save what the web page needs, so docs/index.html can run the whole analysis in a browser."""

import json

import numpy as np
import pandas as pd

from . import event as ev
from .calibrate import measure as weigh_z
from .charts import expected
from .data import CHANNELS, FOLDER, real, simulation, vectors
from .fit import GRID, RATIO, WINDOW, shapes
from .learn import BINS, SLICES, score, score_shapes
from .measure import luck, measure

PAGE = "docs/data.js"
NOTICE = """\
// Collisions: CMS open data (CC0). Detector outline: ispy-webgl, Copyright (c) 2014-2026 iSpy WebGL authors (MIT).
// Full notices: notices.txt
"""


def numbers(values, places: int) -> list:
    return np.round(np.asarray(values, float), places).tolist()


def thin(path: np.ndarray, points: int) -> list:
    """Fewer points along a track, in centimetres."""
    return np.round(path[np.linspace(0, len(path) - 1, points).astype(int)] * 100).astype(int).tolist()


def collision() -> dict:
    """The one collision the page shows in 3D. It's also one of the 278 events."""
    event = ev.load()
    table = pd.read_csv(FOLDER / "4mu_2012.csv")
    row = table[(table["Run"] == 199319) & (table["Event"] == 1203594102)]
    order = np.argsort([-muon["pt"] for muon in event.tables["GlobalMuons_V1"]])
    paths = ev.muon_paths(event)
    return {
        "muons": [thin(paths[i], 40) for i in order],
        "vectors": numbers(sorted(vectors(row)[0].tolist(), key=lambda v: -np.hypot(v[1], v[2])), 2),
        "tracks": [thin(track, 10) for track in ev.tracks(event)],
        "detector": np.round(ev.detector_lines("DTs3D_V1").reshape(-1, 6) * 100).astype(int).tolist(),
        "mass": round(float(row["M"].iloc[0]), 2),
    }


def results() -> dict:
    m, z = measure(True), {kind: weigh_z(kind) for kind in ("mu", "e")}
    return {
        "mass": round(m.mass, 1),
        "low": round(m.low, 1),
        "high": round(m.high, 1),
        "sigma": round(m.sigma, 1),
        "luck": round(float((luck(True) >= m.sigma).mean()) * 100, 1),
        "z": {kind: [round(peak.mass, 2), round(peak.error, 2), peak.pairs] for kind, peak in z.items()},
    }


def build() -> dict:
    events, s = real(), shapes()
    table = simulation()
    sample = table.groupby("truth").sample(1500, random_state=0)
    higgs_scores, background_scores = score_shapes()
    sample = sample[sample["mass"].between(*WINDOW)]
    coarse, edges = slice(None, None, 4), np.arange(70, 351, 5)
    background, higgs = expected(edges, measure(True).events)
    return {
        "collision": collision(),
        "results": results(),
        "spectrum": {"edges": edges.tolist(), "background": numbers(background, 2), "higgs": numbers(higgs, 2)},
        "window": WINDOW,
        "channels": CHANNELS,
        "mass": numbers(events["mass"], 3),
        "channel": events["channel"].map(CHANNELS.index).tolist(),
        "score": numbers(score(events), 4),
        "scores": {
            "edges": numbers(BINS, 5),
            "slices": numbers(SLICES, 3),
            "higgs": numbers(higgs_scores, 4),
            "background": [numbers(line, 4) for line in background_scores],
        },
        "share": numbers(s.share, 4),
        "ratio": numbers(RATIO[coarse], 5),
        "higgs": [numbers(line[coarse], 3) for line in s.higgs],
        "grid": numbers(GRID[coarse], 3),
        "background": [numbers(line[coarse], 6) for line in s.background],
        "sample": {
            "mass": numbers(sample["mass"], 1),
            "score": numbers(score(sample), 3),
            "higgs": (sample["truth"] == "higgs").astype(int).tolist(),
        },
    }


def main() -> None:
    with open(PAGE, "w", encoding="utf8", newline="\n") as file:
        file.write(NOTICE + "const DATA = " + json.dumps(build(), separators=(",", ":")) + ";\n")
    print(f"saved {PAGE}")


if __name__ == "__main__":
    main()
