# The Squeeze Test | Proposal results

The shared-pressure comparison gave a **26.5% median reduction in combined error**. The reduction reached 25% in **1,155 of 2,000 runs (57.75%, rounded to 58%)**. Both numbers come from the same simulated experiments. All data here are synthetic.

[Table 1](Table1.csv) · [Figure 4 values](Figure4.csv) · [Conductivity check](Conductivity.csv) · [All summaries](checks.json) · [Trial data](trials.csv)

## Figures and sources

| Figure | Vector PDF | 600 dpi PNG | Python source |
|---|---|---|---|
| 1. Gel cross-section | [PDF](Gel_Cross_Section.pdf) | [PNG](Gel_Cross_Section.png) | [figures.py](figures.py) |
| 2. Probe and mold | [PDF](Probe_Assembly.pdf) | [PNG](Probe_Assembly.png) | [CAD_Figure.py](CAD_Figure.py) |
| 3. Pressure response | [PDF](Pressure_Response.pdf) | [PNG](Pressure_Response.png) | [figures.py](figures.py) |
| 4. Error reduction | [PDF](Error_Reduction.pdf) | [PNG](Error_Reduction.png) | [figure4.py](figure4.py) |

![Exploded and assembled probe and gel mold](Probe_Assembly.png)

Figure 1 shows the nominal 10 mm tip width. Figure 2 uses the [four printed-part STLs](../cad/). The rounded end leaves an 8 mm flat face on the 10 mm shaft. The ring bore is 10.8 mm. The load cell bridges the 40 mm offset between the tip and arm mount. The mold cavity is 90 × 60 × 35 mm, with 4.2 mm holes for 4 mm rods. The purchased load cell, contact pins and rods are schematic. Use the CAD script's `--stl-only` option to see the openings without the pins and rods.

Figure 3 plots the 20 rounded simulated endpoints supplied for the proposal. The original state files store force in mN. To get force in N, divide the final value by 1,000. Impedance drop is 100 × (1 − final / initial) for the sliding electrodes at a conductivity ratio of 2.

## Table 1

Mean absolute errors across 2,000 shared-pressure experiments.

| Estimator | Pressure (mmHg) | Stiffness (kPa) |
|---|---:|---:|
| Force alone | 2.97 | 0.53 |
| Impedance alone | 1.73 | 1.03 |
| Split | 1.73 | 0.53 |
| Joint fit | 1.66 | 0.54 |

The split method assigns pressure to impedance and stiffness to force. Against that stronger two-sensor comparator the joint fit improves the median score by about 2% on the shared grid. The 26.5% comparison uses the better single sensor in each run.

## Figure 4

![Median and interquartile range of combined error reduction in six simulated designs](Error_Reduction.png)

The full design uses stiffness-dependent pressure ceilings. The remaining rows share the same absolute pressures. Halving or removing the signal changes only the pressure dependence of the impedance reading. Gel variation doubles the gel offsets alone. All noise doubles every noise standard deviation including reference errors.

## How to check the results

Run these commands at the repository root with Python 3.12. This folder uses the parent repository's [original estimator](../model/experiment3d.py) and [20 saved 3D states](../model/states3d). The first verification recomputes the scores from the included rows. The remaining commands repeat the six simulations, verify the new results and redraw the four figures. Run in a working copy because regenerated outputs replace the corresponding files.

```sh
python -m pip install -r proposal-results/requirements.txt
python proposal-results/verify.py
python proposal-results/checks.py 2000 4
python proposal-results/verify.py
python proposal-results/figures.py proposal-results
python proposal-results/CAD_Figure.py --cad cad --out proposal-results
python proposal-results/figure4.py --trials proposal-results/trials.csv --out proposal-results
```

The plotting scripts require Arial Regular and Bold. If needed, append `--fonts /path/to/fonts` to each plotting command. Without `--trials`, figure4.py plots the quartiles stored in the script. Only NumPy is needed to run checks.py and verify.py.

The original calculation used a single BLAS thread per worker. For the same configuration set OPENBLAS_NUM_THREADS, OMP_NUM_THREADS and MKL_NUM_THREADS to 1 before starting Python. Each row of Figure 4 uses seeds 0 through 1999. The six designs reuse seeds for comparisons, so the 12,000 rows represent six scenarios with 2,000 runs each.

## Design and score

The full design runs the original estimator. The shared design uses its response surface and calibration functions. Training gel moduli are 8, 8.8, 9.6, 10.4, 11.2 and 12 kPa. Hidden gel moduli are 8.25, 9, 9.5, 10, 10.75 and 11.75 kPa. All receive 0, 3, 6 and 9 mmHg. Pressure candidates span 0 to 9 in increments of 0.25 mmHg. Stiffness candidates span 8 to 12 in increments of 0.125 kPa. Each setting models three placements and two presses per placement. The shared design changes the stiffness range and pressure distribution as well as the cap.

For each run, average absolute errors for the four conditions and six gels. Compute S = (pressure MAE / 15 + stiffness MAE / 8) / 2. The percentage reduction is 100 × [1 − S(joint) / min(S(force), S(impedance))]. Report the median of the individual reductions and the fraction at least 25%. In the raw CSV, fluid means impedance, both means joint fit and gain is a fraction. The mean errors in Table 1 are rounded after aggregation.

## What drives the electrical change?

Use the two 8 kPa states at 0 and 10 mmHg, the sliding contacts and the 2.5 mm endpoint. Subtract the zero-pressure impedance drop from the 10 mmHg drop. The difference is 2.468 percentage points for equal conductivities and 2.466 points when the fluid is twice as conductive as the gel. A shape change can therefore generate the modeled pressure signal without a conductivity contrast. The ratio of four gives 2.252 points. These calculations establish a mechanism within the model only. The real probe still needs testing.

The scripts reuse saved numerical solutions from the original project. They rerun the simulated experiments without solving the 3D mechanics again. Supplemental analysis, documentation and plotting scripts were developed with AI assistance.
