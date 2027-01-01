# Find the Higgs

Find and weigh the Higgs boson using real collisions from CERN's CMS detector, with an unbinned likelihood fit, CMS's own detector simulation and machine learning.

**Try it:** open [`docs/index.html`](docs/index.html) in a browser. There's nothing to install.
**New to this?** Read the [plain-English explanation](EXPLANATION.md).

![Real events against simulation, the mass scan, the luck test and the machine's scores](img/results.png)

## Results

| | Mass only | Mass and machine learning |
|---|---|---|
| Best fit | 145.3 GeV, tied with 125 | **125.1 GeV** (68% range 124.3 to 126.1) |
| Strength at 125 GeV | 2.3 sigma | **3.3 sigma** |
| Typical strength if the Higgs is real | 2.1 sigma | 2.6 sigma |
| Chance of luck doing this well anywhere | 16% | **0.8%** |

The accepted mass is about 125.2 GeV. On top of the range above, the detector's scale could be off by up to 0.5 GeV.

Mass alone can't find the Higgs in this data. A second lump at 145 GeV fits just as well, and no particle has ever been found there. Looking at *how* each event fell apart breaks the tie. The result is a strong hint, not a discovery, which takes 5 sigma.

## How it works

1. **Check the detector.** Weigh the Z boson, whose mass is already known, from 8,800 pairs of particles. It comes out within 0.4%.
2. **Learn what to expect.** Run about 2.5 million of CMS's simulated collisions through the main rules used to pick the real ones.
3. **Train a model** to tell a Higgs from background by its decay: two masses and five angles. It never sees the total mass.
4. **Fit every event at once**, with the amount of background left free for each kind of event.
5. **Test it against luck** by searching 10,000 made-up experiments with no Higgs in them.

## Checks

- Event masses are worked out from scratch and match CMS's own values for all 278 events.
- A Higgs hidden in made-up data at 125 GeV comes back at 125.0 GeV.
- The model was chosen on made-up data, where it raises the typical strength from 2.1 to 2.6 sigma.
- Real events away from the peak score like simulated background.

## Run it

Needs Python 3.12 or newer.

```bash
python -m venv .venv
.venv\Scripts\activate        # on Mac or Linux: source .venv/bin/activate
pip install -r requirements.txt
```

| Command | What it does | Time |
|---|---|---|
| `python -m higgs.calibrate` | Weighs the Z boson | seconds |
| `python -m higgs.learn` | Trains and tests the model | under a minute |
| `python -m higgs.measure` | The main result | about 2 minutes |
| `python -m higgs.charts` | Draws the charts above | about a minute |
| `python -m higgs.demo` | Rebuilds the web page's data | about a minute |
| `python -m higgs.render` | Draws one real collision as a clip | about a minute |
| `python -m pytest` | Runs the tests | about 2 minutes |

The data is included, so only `render` and `demo` download anything. `higgs/prepare.py` shows how the simulation files were made.

## The files

| File | What's inside |
|---|---|
| [`kinematics.py`](higgs/kinematics.py) | Masses, moving between points of view, and decay angles |
| [`calibrate.py`](higgs/calibrate.py) | The Z boson check |
| [`learn.py`](higgs/learn.py) | The machine learning |
| [`fit.py`](higgs/fit.py) | The likelihood fit, and made-up experiments |
| [`measure.py`](higgs/measure.py) | The final result |
| [`prepare.py`](higgs/prepare.py), [`data.py`](higgs/data.py) | Selecting and loading the data |
| [`event.py`](higgs/event.py), [`render.py`](higgs/render.py) | Drawing a single collision |

## Credits and licence

By Liyam ([kingkamra1729](https://github.com/kingkamra1729)) and Asmi ([asmi14march](https://github.com/asmi14march)).

- **Code:** MIT, see [LICENSE](LICENSE).
- **Data and simulation:** CMS open data from CERN (CC0).
- **Detector drawing:** [ispy-webgl](https://github.com/cms-outreach/ispy-webgl) (MIT).

[THIRD-PARTY.md](THIRD-PARTY.md) has the full notices and data references. This is an independent project, not checked or approved by CERN or CMS.
