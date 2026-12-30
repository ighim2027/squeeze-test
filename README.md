# The Squeeze Test

One probe, two readings at the same spot. A tip presses a gel while a load cell reads force and four electrodes read impedance. The aim is to estimate the gel's stiffness and the water pressure inside it.

**All reported results are simulations. The probe has yet to be built and tested on real gels.**

[Original model and CAD](https://github.com/TSFIRE99-bot/squeeze-test/tree/be8c052c5486a11af5e6b0246520baeffda4f721) · [Analysis and figures](proposal-results/)

## Proposal results

For each simulated run, we compared the joint fit with whichever single sensor had lower combined error. The table reports the median of those percentage reductions.

| Design | Median reduction | Runs reaching the 25% goal |
|---|---:|---:|
| Full pressure range | 37.4% | 1,741 / 2,000 (87.05%) |
| Same pressures for every gel | 26.5% | 1,155 / 2,000 (57.75%) |

[Reproduce the results](proposal-results/) · [Table 1](proposal-results/Table1.csv) · [Figure 4 data](proposal-results/Figure4.csv) · [Trial records](proposal-results/trials.csv) · [Probe and mold](proposal-results/Probe_Assembly.pdf)

The shared-pressure test also narrows the range of gel stiffness. Against a method that uses impedance for pressure and force for stiffness, fitting the two readings jointly improved the median score by just 2.0% on that grid.

![Reduction in combined error in the two main designs and four stress tests](proposal-results/Error_Reduction.png)

## Verify the reported results

From the repository root, run the following with Python 3.12. Verification uses the saved trials and model states and requires only NumPy.

```sh
python -m pip install numpy==2.3.5
python proposal-results/verify.py
```

See the [full instructions](proposal-results/#how-to-check-the-results) to regenerate the simulation trials and figures. Run the original model scripts listed below from the `model` folder.

## What's inside

| File | What it does |
|---|---|
| `model/large3d.py` | 3D model of the gel, channels, latex and tip, with large movements. Also solves the electrical reading on the bent shape. |
| `model/squeeze2d.py`, `model/fluid_signal.py` | The 2D slice and mesh tools that `large3d.py` builds on |
| `model/readings3d.py` | Readings for one gel: `python readings3d.py 8 10 main 2.2` (stiffness in kPa, pressure in mmHg, version, grid size in mm) |
| `model/grid3d.py` | Every gel we need: `python grid3d.py 3 2` (gels at once, threads each). About 35 minutes on 8 cores. |
| `model/extras3d.py`, `model/why_force/offcenter.py` | Small building mistakes: channels too deep or shallow, thin or thick latex, tip off center |
| `model/experiment3d.py` | 2,000 simulated versions of our 6 + 6 gel experiment: `python experiment3d.py 2000 4` |
| `model/baseline3d.py` | Tests a backup for gels that differ from each other: each gel's change from its own zero-pressure reading. `python baseline3d.py 2000 4` |
| `model/states3d/` | Saved readings, so you can rerun the experiment without rerunning the model. All are simulated. `no_latex_0` and `no_latex_8` are a gel with 4 channels and no latex wrap, at 0 and 8 mmHg. |
| `reader/read_pins.py` | Turns a two-channel audio recording into impedance. Tested only on made-up signals. |
| `cad/make_cad.py` and `.stl` files | Tip, electrode ring, arm and six-channel mold. Designed, not printed. |

Python 3 with numpy, scipy, pypardiso (model), trimesh and manifold3d (CAD).

## A mistake we fixed

Our first model assumed small movements. With a stretched latex wrap, that made pressure look like it raises force by 13 to 17%. A 2.5 mm press into 4 mm channels isn't small. `large3d.py` allows large movements, and the rise shrinks to about 1%.

## The noise in the simulated experiment

One standard deviation. They're the numbers in `N0` in `experiment3d.py`.

| What varies | Size | Where the number comes from |
|---|---|---|
| Force, each press | 3% | Load cell specs, 0.05 mm depth error |
| Impedance, each press | 0.5 points | Pass mark of our February test |
| Each change of pressure | 1.5% force, 0.1 points | Our guess |
| Tip 0.5 mm off center | 1% force, 0.2 points | Our model |
| One gel to the next | 3% force, 0.4 points | Our model: channels 0.5 mm, latex 20% off |
| Stiffness we measure in the lab | 5% | Spread of commercial test gels |
| Bottle height | 0.3 mmHg | 4 mm of water |

"Our model" means runs in `extras3d.py`. "Our guess" means we have no source yet. We'll replace all of these with measured noise in March.

## Limits

- The gel is perfect rubber that never loses volume. Real gel can creep and tear.
- The tip is slippery, and the electrode ring keeps its shape.
- Water moves freely, so the model says nothing about slow flow.
- The channels are straight and the gel is the same everywhere.
