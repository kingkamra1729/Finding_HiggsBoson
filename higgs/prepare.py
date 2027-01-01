"""python -m higgs.prepare: rebuild the small files in data/ from CERN's big ones. You don't need to run this.

It reads CMS's own simulated collisions, about 2.5 million of them, which have been through a full simulation of the detector.
It applies the main rules CMS used to pick the real events, and keeps what's left. Needs `pip install uproot aiohttp`, and
reads about 150 MB from CERN.
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .data import FOLDER, download
from .kinematics import describe, four_vectors, mass, pair_up

SOURCE = "https://opendata.cern.ch/eos/opendata/cms/derived-data/AOD2NanoAODOutreachTool/ForHiggsTo4Leptons/{}.root"
PAIRS = {
    "mu": "https://opendata.cern.ch/record/545/files/Dimuon_DoubleMu.csv",
    "e": "https://opendata.cern.ch/record/304/files/dielectron.csv",
}
FILES = {
    "SMHiggsToZZTo4L": ("4mu", "4e", "2e2mu"),
    "ZZTo4mu": ("4mu",),
    "ZZTo4e": ("4e",),
    "ZZTo2e2mu": ("2e2mu",),
}
CUTS = {"Muon": (5.0, 2.4, "pfRelIso04_all"), "Electron": (7.0, 2.5, "pfRelIso03_all")}  # slowest, widest, isolation
KEEP = (100.0, 170.0)  # GeV, the masses where every event is saved. Elsewhere only a histogram is
SHARE = 0.5  # of the background files. Half is plenty
EDGES = np.arange(70.0, 401.0)


def leptons(batch, kind: str):
    """The good muons or electrons in each event, fastest first."""
    import awkward as ak

    slowest, widest, isolation = CUTS[kind]
    get = lambda name: batch[f"{kind}_{name}"]
    good = (get("pt") > slowest) & (abs(get("eta")) < widest) & (get(isolation) < 0.4)
    found = ak.zip({name: get(name)[good] for name in ("pt", "eta", "phi", "charge")})
    return found[ak.argsort(found.pt, ascending=False)]


def first(found, count: int) -> tuple[np.ndarray, np.ndarray]:
    """(four vectors, charges) of the fastest `count` leptons. Every event must have that many."""
    import awkward as ak

    pt, eta, phi, charge = (ak.to_numpy(found[:, :count][name]).astype(float) for name in found.fields)
    return four_vectors(pt, eta, phi), charge


def same_kind(found) -> np.ndarray:
    """Four muons or four electrons."""
    import awkward as ak

    four, charge = first(found[ak.num(found) >= 4], 4)
    neutral = charge.sum(1) == 0
    return pair_up(four[neutral], charge[neutral], np.zeros_like(charge[neutral]))


def two_and_two(muons, electrons) -> np.ndarray:
    import awkward as ak

    both = (ak.num(muons) >= 2) & (ak.num(electrons) >= 2)
    (a, a_charge), (b, b_charge) = (first(found[both], 2) for found in (muons, electrons))
    neutral = (a_charge.sum(1) == 0) & (b_charge.sum(1) == 0)
    four, charge = np.concatenate([a, b], 1)[neutral], np.concatenate([a_charge, b_charge], 1)[neutral]
    return pair_up(four, charge, np.tile([0, 0, 1, 1], (len(four), 1)))


def chosen(four: np.ndarray) -> np.ndarray:
    """The rest of CMS's rules: two fast leptons, and two pairs that could each be a Z."""
    speeds = np.sort(np.hypot(four[..., 1], four[..., 2]), axis=1)
    z1, z2 = mass(four[:, 0] + four[:, 1]), mass(four[:, 2] + four[:, 3])
    return (speeds[:, 3] > 20) & (speeds[:, 2] > 10) & (z1 > 40) & (z1 < 120) & (z2 > 12) & (z2 < 120)


def simulated(name: str, part: int, parts: int, share: float = 1.0) -> tuple[pd.DataFrame, dict]:
    """Read one slice of one of CERN's files."""
    import uproot

    channels, kinds = FILES[name], set()
    for channel in channels:
        kinds |= {"4mu": {"Muon"}, "4e": {"Electron"}, "2e2mu": {"Muon", "Electron"}}[channel]
    wanted = [f"{k}_{v}" for k in kinds for v in ("pt", "eta", "phi", "charge", CUTS[k][2])]
    tree = uproot.open(SOURCE.format(name))["Events"]
    start, stop = (int(tree.num_entries * share) * i // parts for i in (part, part + 1))
    tables, counts = [], {}
    for batch in tree.iterate(wanted, entry_start=start, entry_stop=stop, step_size=50_000):
        found = {kind: leptons(batch, kind) for kind in kinds}
        for channel in channels:
            if channel == "2e2mu":
                four = two_and_two(found["Muon"], found["Electron"])
            else:
                four = same_kind(found["Muon" if channel == "4mu" else "Electron"])
            table = pd.DataFrame(describe(four[chosen(four)]))
            counts[channel] = counts.get(channel, 0) + np.histogram(table["mass"], EDGES)[0]
            tables.append(table[table["mass"].between(*KEEP)].assign(channel=channel))
    return pd.concat(tables), counts


def _job(task):
    return task[0], *simulated(*task, share=1.0 if "Higgs" in task[0] else SHARE)


def pair_masses(kind: str) -> np.ndarray:
    """Masses near the Z of pairs of muons or electrons, in real collisions. Both fast, with opposite charges."""
    table = pd.read_csv(download(PAIRS[kind], FOLDER / "cache" / f"pairs_{kind}.csv")).rename(columns=str.strip)
    good = (table["pt1"] > 20) & (table["pt2"] > 20) & (table["Q1"] != table["Q2"]) & table["M"].between(60, 120)
    good &= (table["eta1"].abs() < 2.4) & (table["eta2"].abs() < 2.4)
    if kind == "mu":
        good &= (table["type1"] == "G") & (table["type2"] == "G")  # "global" muons, seen all the way out
    return table.loc[good, "M"].to_numpy("float32")


def main(parts: int = 4) -> None:
    tasks = [(name, part, parts) for name in FILES for part in range(parts)]
    tables, counts = [], {}
    with ProcessPoolExecutor(12) as pool:
        peaks = {kind: pool.submit(pair_masses, kind) for kind in PAIRS}
        for name, table, found in pool.map(_job, tasks):
            truth = "higgs" if "Higgs" in name else "background"
            print(f"{name}: kept {len(table)} events", flush=True)
            tables.append(table.assign(truth=truth))
            for channel, count in found.items():
                counts[f"{truth}_{channel}"] = counts.get(f"{truth}_{channel}", 0) + count
        np.savez_compressed(FOLDER / "pairs.npz", **{kind: peak.result() for kind, peak in peaks.items()})
    table = pd.concat(tables)
    columns = {c: table[c].to_numpy("float32" if table[c].dtype.kind == "f" else "U10") for c in table}
    np.savez_compressed(FOLDER / "simulation.npz", **columns)
    np.savez_compressed(FOLDER / "histograms.npz", edges=EDGES, **counts)


if __name__ == "__main__":
    main()
