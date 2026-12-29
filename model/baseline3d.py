"""Tests a backup: also press every hidden gel once at zero pressure and use each gel's change from that reading.
Every method gets the extra reading, so the comparison stays fair. python baseline3d.py [runs] [workers]
gel error "constant": the same at every pressure, as in experiment3d.py. "model": what our 3D model says. An error from uneven latex stays the same, but one from misplaced channels grows with pressure."""
import numpy as np, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from experiment3d import N0, FT, grid, truth, RS
def st(n): r = json.load(open(f"states3d/{n}.json")); return np.log(r["F"][-1]), 100 * (r["Z"]["slide 2.0"][-1] / r["Z"]["slide 2.0"][0] - 1)
half = lambda a, b, P: (np.array(st(f"{a}_{P}")) - np.array(st(f"{b}_{P}"))) / 2
CH, LA = [half("deep", "shallow", P) for P in (0, 10)], [half("thin", "thick", P) for P in (0, 10)]           # [force, impedance] error at 0 and 10 mmHg in an 8 kPa gel
SC = np.array(N0["gel"]) / np.sqrt(CH[1] ** 2 + LA[1] ** 2)                                                  # scaled so the total at full pressure equals the size used in the proposal
def run(seed, gelx=1., k=1., shape="constant", base=False):
    r, r2 = np.random.default_rng(seed), np.random.default_rng(10 ** 6 + seed); s = {q: (np.array(v) if isinstance(v, list) else v) * k for q, v in N0.items()}; gE, gX, W0 = grid(True, False); sq = np.sqrt(.5 + .5 / 3)
    def gels(Es, fr):
        m = len(fr[0]); g = np.repeat(np.arange(6), m); E, X = Es[g], np.concatenate(fr) * 1.25; sig = 1 + r.normal(0, s["signal"], 6); u, v = r.normal(size=(6, 2)), r.normal(size=(6, 2)) * s["place"] / np.sqrt(3)
        def read(E, X, g, q):
            y, y0 = truth(E, X), truth(E, 0 * X); y[:, 1] = y0[:, 1] + (y[:, 1] - y0[:, 1]) * sig[g]; x = X[:, None] / 1.25
            off = u[g] * s["gel"] if shape == "constant" else k * SC * (u[g][:, :1] * (CH[0] + (CH[1] - CH[0]) * x) + u[g][:, 1:] * (LA[0] + (LA[1] - LA[0]) * x))
            return y + off * gelx * sq + v[g] + q.normal(size=(len(E), 2)) * s["press"] / np.sqrt(6) + q.normal(size=(len(E), 2)) * s["setting"]
        return E, X, g, read(E, X, g, r), read(Es, 0 * Es, np.arange(6), r2)
    Etr = np.array([4, 6, 8, 8, 10, 12.]) + r.normal(0, .2, 6); Ete = np.array([5, 6.5, 7.5, 9, 10, 11.]) + r.normal(0, .3, 6)
    E, X, g, y, _ = gels(Etr, [np.array([0, .33, .67, 1])] * 6); El = E * np.exp(r.normal(0, s["lab"], 6)[g]); Xl = np.maximum(X * E + r.normal(0, s["bottle"], len(X)), 0) / El
    E2, X2, g2, yt, z0 = gels(Ete, [np.sort(r.uniform(0, 1, 4)) for _ in range(6)]); Er = E2 * np.exp(r.normal(0, s["lab"], 6)[g2]); Pr = np.maximum(X2 * E2 + r.normal(0, s["bottle"], len(X2)), 0); LL = []
    for n in range(2):
        if not base:
            M = FT(El, Xl, n); f = np.linalg.lstsq(M, y[:, n], rcond=None)[0]; e = np.concatenate([y[g == i, n] - M[g == i] @ np.linalg.lstsq(M[g != i], y[g != i, n], rcond=None)[0] for i in range(6)]); LL.append(-.5 * ((yt[:, n][:, None] - (FT(gE, gX, n) @ f)[None]) / np.sqrt((e ** 2).mean())) ** 2); continue
        a = np.arange(0, 24, 4); b = np.setdiff1d(np.arange(24), a); y0, D, A, C = y[a, n], y[b, n] - np.repeat(y[a, n], 3), FT(El[a], 0 * a, n)[:, :2], FT(El[b], Xl[b], n)[:, 2:]; ls = lambda M, q: np.linalg.lstsq(M, q, rcond=None)[0]
        e = np.concatenate([np.stack([np.repeat(y0[i] - A[i] @ ls(np.delete(A, i, 0), np.delete(y0, i)), 3), D[g[b] == i] - C[g[b] == i] @ ls(C[g[b] != i], D[g[b] != i])], 1) for i in range(6)]); V = np.linalg.inv(e.T @ e / len(e))
        G = FT(gE, gX, n); q = np.stack([z0[g2, n][:, None] - (G[:, :2] @ ls(A, y0))[None], (yt[:, n] - z0[g2, n])[:, None] - (G[:, 2:] @ ls(C, D))[None]], -1); LL.append(-.5 * np.einsum("ijk,kl,ijl->ij", q, V, q))
    ep, ee = {}, {}
    for q, ix in dict(force=[0], fluid=[1], both=[0, 1]).items(): l = sum(LL[i] for i in ix); w = np.exp(l - l.max(1, keepdims=True)) * W0; w /= w.sum(1, keepdims=True); ep[q], ee[q] = np.abs(w @ (gE * gX) - Pr).mean(), np.abs(w @ gE - Er).mean()
    S = {q: (ep[q] / 15 + ee[q] / 8) / 2 for q in ep}; return [1 - S["both"] / min(S["force"], S["fluid"]), *[ep[q] for q in ("force", "fluid", "both")], *[S[q] for q in ("force", "fluid", "both")]]
CASES = {f"{sh}, {nm}, {'with' if b else 'no'} zero reading": dict(shape=sh, base=b, **kw) for sh in ("constant", "model") for nm, kw in (("expected", {}), ("gels 2x", dict(gelx=2.)), ("all noise 2x", dict(k=2.))) for b in (False, True)}
def case(j): n, a, b = j; return n, [run(i, **CASES[n]) for i in range(a, b)]
if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 2000; t = time.time(); R = {n: [] for n in CASES}; out = {}; print("gel error at 0 and 10 mmHg [log force, points]: channels", np.round(CH, 3).tolist(), "latex", np.round(LA, 3).tolist())
    with ProcessPoolExecutor(int(sys.argv[2]) if len(sys.argv) > 2 else 2) as ex:
        for n, q in ex.map(case, [(n, a, min(a + 250, N)) for n in CASES for a in range(0, N, 250)]): R[n] += q
    for n, q in R.items(): q = np.array(q); m = q.mean(0); out[n] = dict(cut=float(np.median(q[:, 0])), goal=float((q[:, 0] >= .25).mean()), P=dict(zip(("force", "fluid", "both"), m[1:4])), S=dict(zip(("force", "fluid", "both"), m[4:])), runs=N); print(f"{n:42s} cut {100 * out[n]['cut']:.0f}% | reaches 25%: {100 * out[n]['goal']:.0f}% | pressure error: force {m[1]:.2f} fluid {m[2]:.2f} both {m[3]:.2f} mmHg | score x100: force {100 * m[4]:.1f} fluid {100 * m[5]:.1f} both {100 * m[6]:.1f}")
    json.dump(out, open("baseline3d.json", "w"), indent=1); print(round(time.time() - t), "s")
