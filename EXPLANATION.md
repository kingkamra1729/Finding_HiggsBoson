# How to find a Higgs boson

No physics needed.

## The idea

Imagine a vase that shatters the instant it's made. You never see the vase, only the flying pieces. But if you catch every piece, you can work out how heavy it was.

The Higgs boson is that vase. CERN smashes protons together at nearly the speed of light, and very rarely a crash makes a Higgs. It breaks apart almost at once. Sometimes it leaves four light particles, and those can be caught.

**Why it matters:** the Higgs is the evidence for an invisible field that fills all of space and gives the basic particles their mass. Without it, atoms as we know them couldn't form.

![One real collision. The four red lines are muons](img/collision.png)

*A real collision from 20 July 2012. The four red lines are muons, and together they weigh 125.6 GeV.*

## Weighing something you can't see

Energy and momentum are never lost, so the four pieces together carry exactly what the original had. Add them up and use Einstein's formula:

$$m = \sqrt{E^2 - p_x^2 - p_y^2 - p_z^2}$$

Here *E* is the total energy and each *p* is the total momentum in one direction. Masses are in GeV. A proton is about 1 GeV.

CERN has published 278 collisions that left four electrons or muons (a muon is a heavier cousin of the electron). Work out the mass of each one and count them up:

- **A pile near 91** is the Z boson, a particle known since 1983.
- **A wide hump from about 182** is collisions that made two Z bosons at once.
- **A few extra near 125** are the Higgs.
- **Everything else** is background: ordinary collisions that happened to leave four particles.

A Higgs never announces itself. It shows up as *more events than there should be* in one place.

## Can we trust the detector?

Check your scales with something whose weight you already know. Here that's the Z boson. We get 90.9 GeV from muons and 91.1 from electrons, and the true value is 91.2. So the scale could be off by up to 0.4%, which is about 0.5 GeV for the Higgs.

## The problem with mass alone

Try a Higgs at every mass from 110 to 150 GeV, and ask how well each explains the real events. Two places stand out equally, **125 and 145**. Only one is a particle. The other is most likely luck.

If you already know the answer is 125, it's tempting to ignore the other one. That would be cheating, so we need more evidence.

## What machine learning adds

The Higgs is the only basic particle with no spin. That affects how it falls apart: its pieces fly out at different angles than in ordinary collisions. The pattern is spread over seven numbers at once, so it's hard to see by eye.

A model called *boosted trees* learned the pattern from CMS's simulated collisions, where the right answer is known. Show it one Higgs and one background event, and it picks the Higgs about 71% of the time. Guessing gets 50%.

That's modest, but it's new information. With it, 125 rises from 2.3 to **3.3 sigma**, while 145 falls from 2.3 to 2.0.

### Making sure it isn't cheating

- **It's never told the total mass.** Otherwise it would just learn to pick events at 125.
- **It trains on background from close to 125**, so it can't work out the mass in disguise.
- **It's only tested on events it never saw.**
- **It was chosen on made-up data**, not because we liked its answer on the real events.

### The better number we didn't use

Also telling the model how fast the whole system was moving gave 4.0 sigma instead of 3.3. We left that out. It depends on the simulation getting the *making* of a Higgs right, which is harder than the falling apart, and it's where real background events matched the simulation least well. We had seen both answers when we chose, so you should know that, but we chose the smaller one.

## Is it proof?

No. "Sigma" measures how surprising a result would be if there were no Higgs, and physicists ask for 5 before they claim a discovery.

There's also a catch: the more places you look, the more likely you are to find a lucky bump somewhere. So the program invents 10,000 experiments with no Higgs and searches each one the same way. **About 1 in 125 does as well by pure luck.**

CERN passed 5 sigma in 2012 by also using other ways the Higgs breaks apart, such as into two flashes of light. Two separate detectors, CMS and ATLAS, both found it.

## What's simplified

- **Some background is missing.** The simulation covers real pairs of Zs. It leaves out collisions where something else was mistaken for an electron or muon. Swapping in a completely flat background moves the mass by only 0.1 GeV.
- **The selection is close to CMS's, not identical.**
- **The simulated electrons are a little blurrier** than in CMS's final analysis, which used improved measurements.
- **Away from 125 GeV the model is less reliable**, because it only learned what a 125 GeV Higgs looks like.

## Words used here

| Word | Meaning |
|---|---|
| **Background** | Events that look right but came from something else |
| **Boson** | One of the two families of particles. The Higgs and the Z are both bosons |
| **Decay** | A particle falling apart into lighter ones |
| **GeV** | The unit used here for mass and energy. A proton is about 1 GeV |
| **Likelihood fit** | Finding the explanation that makes the data you saw most likely |
| **Muon** | Like an electron, but about 200 times heavier |
| **Sigma** | How surprising a result would be if it were only luck |
