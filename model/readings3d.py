"""Final readings for one gel: python readings3d.py E P [tag] [h]. tag: main, clamped, nochannels. Saves states3d/*.json (force, water and impedance at every depth)."""
import numpy as np, sys, json, time, os, large3d as L, squeeze2d as s2
DP = (.25, .5, .9, 1.25, 1.7, 2.1, 2.5)
def run(E, P, tag="main", h=1.6, latex=(400., .15), channels=None, name=None, save=False):
    t = time.time(); kw = {}
    if tag == "nochannels": s2.R0 = .4; kw["channels"] = [(28., 32.)]
    if channels: kw["channels"] = channels
    g = L.Gel(h, latex=latex, **kw); r = g.press(E, P, DP, clamped=tag == "clamped"); C = L.Current(g); U = r.pop("U"); r.update(tag=tag, h=h, latex=latex, water=[1000 * (r["V"][0] - v) for v in r["V"]])
    r["Z"] = {f"{p} {c}": [C.z(u, c, p) for u in U] for p in ("slide", "stick") for c in ((1., 2., 4.) if tag == "main" else (2.,))}; r["t"] = round(time.time() - t)
    os.makedirs("states3d", exist_ok=True); n = name or f"{tag}_{E:g}_{P:g}_{h:g}"; json.dump(r, open(f"states3d/{n}.json", "w"))
    if save: m = g.m; k = m.n; np.savez_compressed(f"states3d/{n}.npz", X=m.X, T=m.T, top=m.edges3(m.top), loops=np.stack([m.edges3(l) for l in m.loops]), u=np.stack([u.reshape(-1, 3)[:k, :2] for u in U]).astype("f4"))
    dz = lambda k: 100 * (r["Z"][k][-1] / r["Z"][k][0] - 1); print(f"{n}: force {r['F'][4]:.1f} at 1.25 mm, {r['F'][-1]:.1f} mN at 2.5 mm | water {r['water'][-1]:.0f} uL | impedance slide {dz('slide 2.0'):+.2f}% stick {dz('stick 2.0'):+.2f}% | {r['t']} s", flush=True); return r
if __name__ == "__main__": a = sys.argv; run(float(a[1]), float(a[2]), a[3] if len(a) > 3 else "main", float(a[4]) if len(a) > 4 else 1.6, save=True)
