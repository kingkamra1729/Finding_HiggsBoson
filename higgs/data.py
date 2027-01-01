"""Loads the collisions: CERN's real ones, and the simulated ones prepare.py picked out."""

from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .kinematics import describe, pair_up

FOLDER = Path(__file__).parent.parent / "data"
OUT = Path(__file__).parent.parent / "out"
CHANNELS = ("4mu", "4e", "2e2mu")
NAMES = {"4mu": "4 muons", "4e": "4 electrons", "2e2mu": "2 electrons + 2 muons"}


def download(url: str, path: Path) -> Path:
    """Fetch a file once and keep it."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {url}")
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        path.write_bytes(response.content)
    return path


def vectors(table: pd.DataFrame) -> np.ndarray:
    """(events, 4, 4): energy and momentum of each particle, in the order kinematics.py wants."""
    four = np.stack([table[[f"{part}{i}" for part in ("E", "px", "py", "pz")]].to_numpy() for i in range(1, 5)], 1)
    charge, kind = (table[[f"{name}{i}" for i in range(1, 5)]].to_numpy() for name in ("Q", "PID"))
    return pair_up(four, charge, abs(kind))


@cache
def real() -> pd.DataFrame:
    """The 278 real events CMS released from 2011 and 2012."""
    tables = []
    for channel in CHANNELS:
        for year in (2011, 2012):
            table = pd.read_csv(FOLDER / f"{channel}_{year}.csv")
            slowest = table[[f"pt{i}" for i in range(1, 5)]].min(axis=1)
            tables.append(pd.DataFrame(describe(vectors(table))).assign(channel=channel, year=year, slowest=slowest))
    return pd.concat(tables, ignore_index=True)


@cache
def simulation() -> pd.DataFrame:
    """CMS's simulated events between 100 and 170 GeV. `truth` says which ones really were a Higgs."""
    with np.load(FOLDER / "simulation.npz") as saved:
        return pd.DataFrame({name: saved[name] for name in saved.files})


def histograms() -> dict[str, np.ndarray]:
    with np.load(FOLDER / "histograms.npz") as saved:
        return {name: saved[name] for name in saved.files}


def pairs(kind: str) -> np.ndarray:
    with np.load(FOLDER / "pairs.npz") as saved:
        return saved[kind].astype(float)
