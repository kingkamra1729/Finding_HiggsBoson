"""Read one real collision, and the outline of the detector that recorded it.

The event is CMS open data (CC0) from CERN: run 199319, event 1203594102, 20 July 2012. It has four muons and is a candidate
for a Higgs boson falling apart. The detector outlines come from CMS's own event viewer, ispy-webgl (MIT licence).
"""

import json
import re
import struct
import zipfile
from dataclasses import dataclass

import numpy as np

from .data import FOLDER, download

CACHE = FOLDER / "cache"
EVENTS = "https://opendata.cern.ch/record/5200/files/Hto4l_120-130GeV.ig"
DETECTOR = "https://raw.githubusercontent.com/cms-outreach/ispy-webgl/master/geometry/gltf/{}.glb"
NAME = "Events/Run_199319/Event_1203594102"
MUON_MASS = 0.10566  # GeV


@dataclass(frozen=True)
class Event:
    tables: dict[str, list[dict]]
    links: dict[str, list[tuple[int, int]]]


def load(name: str = NAME) -> Event:
    """An .ig file is a zip of almost-JSON: single quotes, round brackets and the odd nan."""
    text = zipfile.ZipFile(download(EVENTS, CACHE / "higgs.ig")).read(name).decode()
    text = text.replace("'", '"').replace("(", "[").replace(")", "]")
    raw = json.loads(re.sub(r"(?<![\w\"])-?(nan|inf)(?!\w)", "0", text))
    names = {key: [column[0] for column in columns] for key, columns in raw["Types"].items()}
    tables = {key: [dict(zip(names[key], row)) for row in rows] for key, rows in raw["Collections"].items()}
    links = {key: [(a[1], b[1]) for a, b in pairs] for key, pairs in raw["Associations"].items()}
    return Event(tables, links)


def detector_lines(part: str) -> np.ndarray:
    """The line segments (n, 2, 3) of one detector part, read straight from its .glb file."""
    data = download(DETECTOR.format(part), CACHE / f"{part}.glb").read_bytes()
    size = struct.unpack("<I", data[12:16])[0]
    layout, blob = json.loads(data[20 : 20 + size]), data[28 + size :]

    def read(index: int) -> np.ndarray:
        a = layout["accessors"][index]
        view = layout["bufferViews"][a["bufferView"]]
        kind = {5126: "<f4", 5125: "<u4", 5123: "<u2"}[a["componentType"]]
        width = {"VEC3": 3, "SCALAR": 1}[a["type"]]
        start = view.get("byteOffset", 0) + a.get("byteOffset", 0)
        return np.frombuffer(blob, kind, a["count"] * width, start).reshape(-1, width)

    found = []
    for mesh in layout["meshes"]:
        for shape in mesh["primitives"]:
            if shape.get("mode", 4) != 1:  # 1 means lines
                continue
            points = read(shape["attributes"]["POSITION"])
            if "indices" in shape:
                points = points[read(shape["indices"])[:, 0]]
            found.append(points[: len(points) // 2 * 2].reshape(-1, 2, 3))
    return np.concatenate(found)


def curve(start, start_way, end, end_way, points: int = 40) -> np.ndarray:
    """A track between two measured points, drawn like CMS's own viewer does (a cubic through both directions)."""
    start, start_way, end, end_way = map(np.asarray, (start, start_way, end, end_way))
    reach = np.linalg.norm(end - start) / 3
    a = start + start_way / np.linalg.norm(start_way) * reach
    b = end - end_way / np.linalg.norm(end_way) * reach
    t = np.linspace(0, 1, points)[:, None]
    return (1 - t) ** 3 * start + 3 * (1 - t) ** 2 * t * a + 3 * (1 - t) * t**2 * b + t**3 * end


def tracks(event: Event, slowest: float = 0.5) -> list[np.ndarray]:
    """Every charged particle's path near the collision, skipping the very slow ones."""
    table, extra = event.tables["Tracks_V3"], event.tables["Extras_V1"]
    pairs = [(table[i], extra[j]) for i, j in event.links["TrackExtras_V1"]]
    return [curve(t["pos"], t["dir"], x["pos_2"], x["dir_2"]) for t, x in pairs if t["pt"] > slowest]


def _momentum(muon: dict) -> np.ndarray:
    way = [np.cos(muon["phi"]), np.sin(muon["phi"]), np.sinh(muon["eta"])]
    return muon["pt"] * np.array(way)


def muon_paths(event: Event) -> list[np.ndarray]:
    """The four muons, all the way out through the detector."""
    extra = event.tables["Extras_V1"]
    links = dict(event.links["MuonTrackExtras_V1"])
    outwards = lambda point, way: np.array(way) * np.sign(np.dot(point, way))
    paths = []
    for i, muon in enumerate(event.tables["GlobalMuons_V1"]):
        x = extra[links[i]]
        ends = [(x["pos_1"], x["dir_1"]), (x["pos_2"], x["dir_2"])]
        inner, outer = sorted(ends, key=lambda end: np.linalg.norm(end[0]))
        first = curve(muon["rp"], _momentum(muon), inner[0], outwards(*inner), 60)
        paths.append(np.vstack([first, curve(inner[0], outwards(*inner), outer[0], outwards(*outer), 30)]))
    return paths


def mass(muons: list[dict]) -> float:
    """The mass (GeV) of whatever fell apart into these muons: E² - p², Einstein's formula with the motion taken out."""
    p = np.array([_momentum(m) for m in muons])
    energy = np.sqrt((p**2).sum(1) + MUON_MASS**2).sum()
    return float(np.sqrt(energy**2 - (p.sum(0) ** 2).sum()))
