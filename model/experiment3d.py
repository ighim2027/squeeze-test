"""Plays out the whole project many times with the large-movement readings: fit a small model on 6 gels, then estimate pressure and stiffness of 6 hidden gels.
Readings at 2.5 mm: force (N) and impedance change (% points). Three spots per gel, two presses per spot. python experiment3d.py [runs] [workers]"""
import numpy as np, json, sys, time, glob
from concurrent.futures import ProcessPoolExecutor
RS = [r for r in (json.load(open(f)) for f in sorted(glob.glob("states3d/main_*_2.2.json")))]; PAD = "slide 2.0"
E0 = np.array([r["E"] for r in RS]); X0 = np.array([r["P"] for r in RS]) / E0; FO = np.array([r["F"][-1] for r in RS]); DZ = np.array([100 * (r["Z"][PAD][-1] / r["Z"][PAD][0] - 1) for r in RS])
B = lambda E, X: np.stack([np.ones_like(E), np.log(E), X, np.log(E) ** 2, X ** 2, X * np.log(E), X ** 3], -1); TR = [np.linalg.lstsq(B(E0, X0), y, rcond=None)[0] for y in (np.log(FO), DZ)]; truth = lambda E, X: np.stack([B(E, X) @ c for c in TR], -1)
# Expected noise, one standard deviation, as [force (fraction), impedance change (points)]. Sources: gel = channels 0.5 mm off (1.4%, 0.35) with latex 20% off (2.5%, 0.14); place = tip 0.5 mm off (0.8%, 0.17), rounded up; the rest are in Figure 3D of the proposal.
N0 = dict(press=[.03, .5], setting=[.015, .1], gel=[.03, .4], place=[.01, .2], signal=.06, lab=.05, bottle=.3)
GE = np.linspace(4, 12, 33)
def grid(limit, hide):                                        # what every method knows beforehand: stiffness 4 to 12 kPa and the pressure range, nothing else
    if hide: a, p = [q.ravel() for q in np.meshgrid(GE, np.linspace(0, 15, 31))]; return a, p / a, np.ones_like(a)
    if limit: a, x = [q.ravel() for q in np.meshgrid(GE, np.linspace(0, 1.25, 26))]; return a, x, a.copy()
    a, p = [q.ravel() for q in np.meshgrid(GE, np.linspace(0, 6, 25))]; return a, p / a, np.ones_like(a)
def FT(E, X, n):
    Y = np.minimum(X, 1.25); return np.stack([np.ones_like(E), np.log(E), X] if n == 0 else [np.ones_like(E), np.log(E), X, Y ** 2 + 2.5 * (X - Y)], -1)      # past 1.25 (only when the limit is hidden) the curve goes on as a straight line
       # few-number model fitted to the first 6 gels
def run(seed, k=1., limit=True, hide=False, half=1., gelx=1., only=None, spots=3, npl=2):
    """k: noise level. limit: pressure stops at 1.25 mmHg per kPa and every method knows it (False: every gel gets the same 0 to 6 mmHg). hide: gels still stop there, but no method is told. half: share of the pressure signal in the fluid reading that is real."""
    r = np.random.default_rng(seed); s = {q: (np.array(v) if isinstance(v, list) else v) * (k if only is None or q == only else 1.) for q, v in N0.items()}; gE, gX, W0 = grid(limit, hide)
    def gels(Es, fr):
        E = np.repeat(Es, len(fr[0])); g = np.repeat(np.arange(len(Es)), len(fr[0])); X = np.concatenate(fr) * 1.25 if limit else np.concatenate(fr) * 6 / E; y = truth(E, X); y0 = truth(E, 0 * X); y[:, 1] = y0[:, 1] + half * (y[:, 1] - y0[:, 1]) * (1 + r.normal(0, s["signal"], len(Es))[g])
        return E, X, g, y + (r.normal(size=(len(Es), 2)) * s["gel"] * gelx * np.sqrt(.5 + .5 / spots))[g] + (r.normal(size=(len(Es), 2)) * s["place"] / np.sqrt(spots))[g] + r.normal(size=(len(E), 2)) * s["press"] / np.sqrt(npl * spots) + r.normal(size=(len(E), 2)) * s["setting"]
    Etr = np.array([4, 6, 8, 8, 10, 12.]) + r.normal(0, .2, 6); Ete = np.array([5, 6.5, 7.5, 9, 10, 11.]) + r.normal(0, .3, 6); fr = [np.array([0, .33, .67, 1])] * 6
    E, X, g, y = gels(Etr, fr); El = E * np.exp(r.normal(0, s["lab"], 6)[g]); Xl = np.maximum(X * E + r.normal(0, s["bottle"], len(X)), 0) / El; fit, sd = [], []
    for n in range(2):
        M = FT(El, Xl, n); fit.append(np.linalg.lstsq(M, y[:, n], rcond=None)[0]); e = np.concatenate([y[g == i, n] - M[g == i] @ np.linalg.lstsq(M[g != i], y[g != i, n], rcond=None)[0] for i in range(6)]); sd.append(np.sqrt((e ** 2).mean()))
    E, X, g, y = gels(Ete, [np.sort(r.uniform(0, 1, 4)) for _ in range(6)]); Er = E * np.exp(r.normal(0, s["lab"], 6)[g]); Pr = np.maximum(X * E + r.normal(0, s["bottle"], len(X)), 0); LL = [-.5 * ((y[:, n][:, None] - (FT(gE, gX, n) @ fit[n])[None]) / sd[n]) ** 2 for n in range(2)]; ep, ee = {}, {}
    for q, ix in dict(guess=[], force=[0], fluid=[1], both=[0, 1]).items():
        l = sum((LL[i] for i in ix), np.zeros((len(E), len(gE)))); w = np.exp(l - l.max(1, keepdims=True)) * W0; w /= w.sum(1, keepdims=True); ep[q] = np.abs(w @ (gE * gX) - Pr).reshape(6, 4).mean(1); ee[q] = np.abs(w @ gE - Er).reshape(6, 4).mean(1)
    sc = {q: (ep[q] / 15 + ee[q] / 8) / 2 for q in ep}; cut = lambda i: 1 - sc["both"][i].mean(-1) / np.minimum(sc["force"][i].mean(-1), sc["fluid"][i].mean(-1)); lo, hi = np.percentile(cut(r.integers(0, 6, (1000, 6))), [2.5, 97.5])
    return dict(cut=float(cut(np.arange(6))), lo=float(lo), P={q: float(v.mean()) for q, v in ep.items()}, E={q: float(v.mean()) for q, v in ee.items()}, S={q: float(v.mean()) for q, v in sc.items()})
CASES = {"expected": {}, "2x": dict(k=2.), "3x": dict(k=3.), "same range": dict(limit=False), "limit hidden": dict(hide=True), "gels 2x": dict(gelx=2.), "half signal": dict(half=.5), "no signal": dict(half=0.), "2x press": dict(k=2., only="press"), "2x lab": dict(k=2., only="lab"), "2x place": dict(k=2., only="place")}
def case(j): n, a, b = j; return n, [run(i, **CASES[n]) for i in range(a, b)]
if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 2000; t = time.time(); print(len(RS), "gel states; largest misfit of the smooth map: force %.2f%%, impedance %.3f points" % (100 * np.abs(B(E0, X0) @ TR[0] - np.log(FO)).max(), np.abs(B(E0, X0) @ TR[1] - DZ).max())); R = {n: [] for n in CASES}
    with ProcessPoolExecutor(int(sys.argv[2]) if len(sys.argv) > 2 else 2) as ex:
        for n, q in ex.map(case, [(n, a, min(a + 250, N)) for n in CASES for a in range(0, N, 250)]): R[n] += q
    out = {}
    for n, q in R.items():
        m = lambda f: float(np.mean([f(r) for r in q])); o = out[n] = dict(cut=float(np.median([r["cut"] for r in q])), goal=m(lambda r: r["cut"] >= .25), above0=m(lambda r: r["lo"] > 0), P={s: m(lambda r: r["P"][s]) for s in q[0]["P"]}, E={s: m(lambda r: r["E"][s]) for s in q[0]["E"]}, runs=N)
        print(f"{n:12s} cut {100*o['cut']:.0f}% | reaches 25%: {100*o['goal']:.0f}% | 95% interval above zero: {100*o['above0']:.0f}% | pressure error: guess {o['P']['guess']:.2f} force {o['P']['force']:.2f} fluid {o['P']['fluid']:.2f} both {o['P']['both']:.2f} mmHg | stiffness: guess {o['E']['guess']:.2f} force {o['E']['force']:.2f} fluid {o['E']['fluid']:.2f} both {o['E']['both']:.2f} kPa")
    json.dump(out, open("experiment3d.json", "w"), indent=1); print(round(time.time() - t), "s")
