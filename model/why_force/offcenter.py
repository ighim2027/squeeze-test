"""What a crooked placement does: tip and pads x0 mm off the center line. python offcenter.py E P"""
import sys, os, json; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np, large3d as L
E, P = float(sys.argv[1]), float(sys.argv[2]); out = {}
for x0 in (0., .5, 1.):
    g = L.Gel(2.2, full=True, x0=x0); C = L.Current(g); r = g.press(E, P, depths=(.25, .75, 1.5, 2.5)); z = [C.z(r["U"][k], 2., p) for p in ("slide", "stick") for k in (0, -1)]; out[x0] = (r["F"][-1], 100 * (z[1] / z[0] - 1), 100 * (z[3] / z[2] - 1)); print(f"E={E:g} P={P:g} off by {x0} mm: force {r['F'][-1]:.1f} mN, impedance change slide {out[x0][1]:.2f}% stick {out[x0][2]:.2f}%", flush=True)
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), f"off_{E:g}_{P:g}.json"), "w"))
