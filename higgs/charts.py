"""python -m higgs.charts: draw the results."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from .data import CHANNELS, OUT, histograms, real
from .fit import shapes
from .learn import exam, lessons
from .measure import FINE, Measurement, luck, measure

BLUE, ORANGE, INK, GREY, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7"
DASHED = (0, (6, 4))


def dress(axes, title: str, subtitle: str, xlabel: str, ylabel: str) -> None:
    axes.set_title(title, loc="left", fontsize=14, fontweight="bold", color=INK, pad=26)
    axes.text(0, 1.03, subtitle, transform=axes.transAxes, color=GREY)
    axes.set_xlabel(xlabel, color=GREY)
    axes.set_ylabel(ylabel, color=GREY)
    axes.grid(axis="y", color=GRID, lw=1)
    axes.set_axisbelow(True)
    axes.tick_params(colors=GREY, length=0)
    axes.spines[["top", "right", "left"]].set_visible(False)
    axes.spines["bottom"].set_color("#c2c2c2")


def expected(edges: np.ndarray, higgs_events: float) -> tuple[np.ndarray, np.ndarray]:
    """What the simulation predicts in each bin: background, scaled to match the data above 180 GeV, and Higgs."""
    counts, events = histograms(), real()
    background, higgs = np.zeros(len(edges) - 1), np.zeros(len(edges) - 1)
    for channel, share in zip(CHANNELS, shapes().share, strict=True):
        line, signal = counts[f"background_{channel}"], counts[f"higgs_{channel}"]
        above = counts["edges"][:-1] >= 180
        mine = events[(events["channel"] == channel) & events["mass"].between(180, 400)]
        background += np.histogram(counts["edges"][:-1], edges, weights=line * len(mine) / line[above].sum())[0]
        higgs += np.histogram(counts["edges"][:-1], edges, weights=signal / signal.sum() * higgs_events * share)[0]
    return background, higgs


def spectrum(axes, m: Measurement, low: int = 70, high: int = 350, width: int = 5) -> None:
    edges = np.arange(low, high + 1, width)
    background, higgs = expected(edges, m.events)
    seen, middle = np.histogram(real()["mass"], edges)[0], (edges[1:] + edges[:-1]) / 2
    axes.stairs(background, edges, fill=True, color=BLUE, label="simulated background")
    axes.stairs(background + higgs, edges, baseline=background, fill=True, color=ORANGE, label="simulated Higgs")
    axes.errorbar(middle, seen, np.sqrt(seen), fmt="o", ms=5, lw=1, color=INK, mec="white", label="CERN's real events")
    axes.set(xlim=(low, high), ylim=(0, None))
    axes.legend(frameon=False, labelcolor=GREY)
    dress(axes, "Real events against simulation", "Background scaled to match the data above 180 GeV",
          "mass of the four particles (GeV)", f"events per {width} GeV")  # fmt: skip


def scan(axes, m: Measurement) -> None:
    axes.plot(FINE, np.sqrt(measure(False).gain), color=ORANGE, lw=2, label="mass only")
    axes.plot(FINE, np.sqrt(m.gain), color=BLUE, lw=2, label="mass and machine score")
    axes.legend(frameon=False, labelcolor=GREY, loc="center left", bbox_to_anchor=(0, 0.72))
    axes.plot(m.mass, m.sigma, "o", color=BLUE, ms=9, mec="white", mew=2)
    axes.text(m.mass + 1.5, m.sigma, f"{m.mass:.1f} GeV, {m.sigma:.1f} sigma", va="center", color=INK, fontweight="bold")
    axes.axhline(5, color=GREY, lw=1.5, ls=DASHED)
    axes.text(110.3, 5.1, "5 sigma: enough to claim a discovery", color=INK)
    axes.set(xlim=(110, 150), ylim=(0, 5.8))
    dress(axes, "Where does a Higgs fit best?", "How much better the data fits with a Higgs there than with none",
          "Higgs mass being tried (GeV)", "improvement (sigma)")  # fmt: skip


def chance(axes, m: Measurement) -> None:
    best = luck(True)
    share = (best >= m.sigma).mean()
    edges = np.arange(0, 5.01, 0.25)
    counts = np.histogram(best, edges)[0]
    axes.bar(edges[:-1], counts, 0.25, align="edge", color=BLUE, edgecolor="white", linewidth=1)
    axes.axvline(m.sigma, color=GREY, lw=1.5, ls=DASHED)
    axes.text(m.sigma + 0.08, counts.max(), f"CERN's data: {m.sigma:.1f}\n{share:.1%} do this well", va="top", color=INK)
    axes.set_xlim(0, 5)
    dress(axes, "Could it be luck?", f"Best bump in each of {len(best):,} experiments with no Higgs",
          "best bump found (sigma)", "experiments")  # fmt: skip


def scores(axes) -> None:
    _, truth = lessons()
    marks, edges = exam(), np.linspace(0, 1, 26)
    for is_higgs, colour, name in ((False, BLUE, "background"), (True, ORANGE, "Higgs")):
        values = marks[truth == is_higgs]
        weights = np.full(len(values), 100 / len(values))
        axes.hist(values, edges, weights=weights, histtype="step", lw=2, color=colour, label=f"simulated {name}")
    axes.yaxis.set_major_locator(MaxNLocator(6))
    axes.set_xlim(0, 1)
    axes.legend(frameon=False, labelcolor=GREY, loc="upper left")
    dress(axes, "What the machine learned", "Scores for simulated events it had never seen",
          "score (0 looks ordinary, 1 looks like a Higgs)", "% of events")  # fmt: skip


def main() -> None:
    figure, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(15, 11))
    m = measure(True)
    spectrum(a, m)
    scan(b, m)
    chance(c, m)
    scores(d)
    figure.tight_layout(h_pad=4, w_pad=4)
    OUT.mkdir(exist_ok=True)
    figure.savefig(OUT / "results.png", dpi=130)
    print(f"saved {OUT / 'results.png'}")


if __name__ == "__main__":
    main()
