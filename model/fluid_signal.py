"""How much does the electrical reading (impedance) change as the tip presses in and channel water moves away?
Current spreads in 3D through gel (conductivity 1) and channels (conductivity c). Fields are split into waves along the channels.
The change per mm of press uses the first-order shape formula: dZ = - integral of  E_a . [div(v) I - grad v - grad v^T] . E_b."""
import numpy as np, scipy.sparse as sp, sys, json, time, glob
from scipy.sparse.linalg import splu
from concurrent.futures import ProcessPoolExecutor
L, D = 90., 35.; YS = np.r_[np.arange(0, 14, .5), np.arange(14, 45.1, 1.)]; NM = 60; RP = 1.0
CONF = {f"across {a:g}/{b:g}": ("X", a, b) for a, b in ((7.5, 12.5), (7.5, 17.5), (10, 20))} | {f"along {a:g}/{b:g}": ("Y", a, b) for a, b in ((7.5, 12.5), (7.5, 17.5), (10, 20))} | {f"square {a:g},{b:g}": ("S", a, b) for a, b in ((5.5, 5.5), (7.5, 7.5), (4, 7.5), (7.5, 4))}
def fill(d):
    """Quarter the gel triangles and add a mesh inside every channel. Returns nodes, triangles, water flag, and matrix taking gel-node values to all nodes."""
    x, T = d["x"], d["T"]; n = len(x); t4 = np.concatenate([T[:, [0, 3, 5]], T[:, [3, 1, 4]], T[:, [5, 4, 2]], T[:, [3, 4, 5]]]); P = [x]; TT = [t4]; W = [np.zeros(len(t4), bool)]; I, J, V = [np.arange(n)], [np.arange(n)], [np.ones(n)]; N = n
    for e3 in d["loops"]:
        nxt = {}; [nxt.setdefault(a, []).append((m, b)) or nxt.setdefault(b, []).append((m, a)) for a, b, m in e3]; ring = []; prev, cur = None, e3[0, 0]
        for _ in range(len(e3)):
            m, b = [q for q in nxt[cur] if q[0] != prev][0]; ring += [cur, m]; prev, cur = m, b
        ring = np.array(ring); k = len(ring); c = x[ring].mean(0); lev = [ring]; fr = (.75, .5, .25)
        for f in fr: P.append(c + f * (x[ring] - c)); lev.append(np.arange(N, N + k)); I += [np.arange(N, N + k), np.repeat(np.arange(N, N + k), k)]; J += [ring, np.tile(ring, k)]; V += [np.full(k, f), np.full(k * k, (1 - f) / k)]; N += k
        P.append(c[None]); I.append(np.full(k, N)); J.append(ring); V.append(np.full(k, 1 / k)); cen = N; N += 1; r = np.roll(np.arange(k), -1)
        for a, b in zip(lev[:-1], lev[1:]): TT += [np.stack([a, a[r], b[r]], 1), np.stack([a, b[r], b], 1)]; W += [np.ones(2 * k, bool)]
        TT.append(np.stack([lev[-1], lev[-1][r], np.full(k, cen)], 1)); W.append(np.ones(k, bool))
    P = np.concatenate(P); T = np.concatenate(TT); E = sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), shape=(N, n)); a = P[T]; A = (a[:, 1, 0] - a[:, 0, 0]) * (a[:, 2, 1] - a[:, 0, 1]) - (a[:, 1, 1] - a[:, 0, 1]) * (a[:, 2, 0] - a[:, 0, 0]); T[A < 0] = T[A < 0][:, ::-1]
    return P, T, np.concatenate(W), E
class Cond:
    def __init__(s, P, T, W, top, c):
        s.P, s.T, s.sig = P, T, np.where(W, c, 1.); a = P[T]; e = np.stack([a[:, 2] - a[:, 1], a[:, 0] - a[:, 2], a[:, 1] - a[:, 0]], 1); s.A = ((a[:, 1, 0] - a[:, 0, 0]) * (a[:, 2, 1] - a[:, 0, 1]) - (a[:, 1, 1] - a[:, 0, 1]) * (a[:, 2, 0] - a[:, 0, 0])) / 2; s.g = np.stack([-e[..., 1], e[..., 0]], 2) / (2 * s.A[:, None, None]) ; n = len(P)
        r, q = np.repeat(T, 3, 1).ravel(), np.tile(T, (1, 3)).ravel(); S = lambda K: sp.csc_matrix((K.ravel(), (r, q)), shape=(n, n)); w = s.sig * s.A; s.K = S(np.einsum("e,eai,ebi->eab", w, s.g, s.g)); s.M = S(w[:, None, None] * (np.ones((3, 3)) + np.eye(3)) / 12); s.top = np.unique(top); s.n = n
    def load(s, x0, half):                                            # electrode of radius RP at |x| = x0, spread over surface nodes
        xt = s.P[s.top, 0]; w = np.exp(-((xt - x0) / RP) ** 2) * np.gradient(np.sort(xt))[np.argsort(np.argsort(xt))]; f = np.zeros(s.n); f[s.top] = w / w.sum() * half; return f
    def waves(s, f, odd):
        out = []; fr = np.where(s.P[:, 0] > 1e-9)[0] if odd else np.arange(s.n)
        for j in range(NM):
            k = 2 * np.pi * j / L
            if j == 0 and not odd: out.append(np.zeros((s.n, f.shape[1]))); continue     # never needed: those pairs sum to zero
            u = np.zeros((s.n, f.shape[1])); u[fr] = splu((s.K + k * k * s.M)[fr][:, fr]).solve(f[fr]); out.append(u)
        return np.array(out)
def analyse(d, c, vs, conf=CONF):
    P, T, W, E = fill(d); s = Cond(P, T, W, d["top"], c); k = 2 * np.pi * np.arange(NM) / L; sm = np.exp(-(k * RP) ** 2 / 4); res = {}; odd = sorted({v for q in conf.values() if q[0] != "Y" for v in (q[1:] if q[0] == "X" else q[1:2])}); Fo = np.stack([s.load(x, 1.) for x in odd], 1); Uo = s.waves(Fo, True); f0 = s.load(0., .5)[:, None]; Ue = s.waves(f0, False)
    ys = np.concatenate([-YS[:0:-1], YS]); wy = np.r_[0, np.diff(ys)] / 2 + np.r_[np.diff(ys), 0] / 2; full = {}
    for name, v in vs.items():
        v = v.astype(float); flip = v[:0:-1] * np.array([1, 1, -1]); vv = np.concatenate([flip, v]); full[name] = np.stack([np.asarray(E @ q) for q in vv]); 
    def field(x_i, y0, kind):                                           # potential on (y, node) for unit current pair
        if kind == "Y": a = (4 / L) * np.sin(k * y0) * sm; return np.einsum("yj,jn->yn", np.sin(np.outer(ys, k)) * a, Ue[:, :, 0]), np.einsum("yj,jn->yn", np.cos(np.outer(ys, k)) * a * k, Ue[:, :, 0])
        a = np.where(np.arange(NM) == 0, 1, 2) / L * sm; u = Uo[:, :, x_i]; return np.einsum("yj,jn->yn", np.cos(np.outer(ys - y0, k)) * a, u), -np.einsum("yj,jn->yn", np.sin(np.outer(ys - y0, k)) * a * k, u)
    for nm, (kd, a, b) in conf.items():
        if kd == "X": A, B, fb, yb, mul = field(odd.index(b), 0, "X"), field(odd.index(a), 0, "X"), Fo[:, odd.index(a)], 0., 2
        elif kd == "Y": A, B = field(0, b, "Y"), field(0, a, "Y"); fb, yb, mul = 2 * f0[:, 0], a, 2
        else: A, B, fb, yb, mul = field(odd.index(a), b, "S"), field(odd.index(a), -b, "S"), Fo[:, odd.index(a)], -b, 2
        g = lambda F: np.concatenate([np.einsum("eai,yea->yei", s.g, F[0][:, s.T]), F[1][:, s.T].mean(2)[..., None]], 2); GA, GB = g(A), g(B); w = s.sig * s.A; Z = 2 * np.einsum("e,y,yei,yei->", w, wy, GA, GB)
        r = dict(Z=Z)
        for name, v in full.items():
            gv = np.zeros((len(ys), len(s.T), 3, 3)); gv[..., :2] = np.einsum("eaj,yeai->yeij", s.g, v[:, s.T]); dy = np.gradient(v, ys, axis=0); gv[..., 2] = dy[:, s.T].mean(2); div = np.trace(gv, axis1=2, axis2=3)
            r[name] = -2 * np.einsum("e,y,ye->", w, wy, div * (GA * GB).sum(2) - np.einsum("yei,yeij,yej->ye", GA, gv, GB) - np.einsum("yei,yeji,yej->ye", GA, gv, GB)) / Z * 100
        res[nm] = r
    return res
def one(j):
    f, c = j; d = dict(np.load(f)); r = analyse(d, c, {"open": d["vo"], "clamped": d["vc"]}); b = f.replace(".npz", "").split("_"); return dict(E=float(b[1][1:]), P=float(b[2][1:]), c=c, latex=b[3] + b[4], res=r)
def test():
    """Formula against really moving the mesh: a push that is the same all along y, plus Z of a uniform half space."""
    d = dict(np.load("state_E8_P5_L400_t0.15.npz")); v = np.zeros((len(YS), len(d["x"]), 3)); x = d["x"]; v[:, :, 1] = -np.exp(-(x[:, 0] / 6) ** 2) * (x[:, 1] / 35) ** 2; cf = {"across 7.5/12.5": ("X", 7.5, 12.5), "along 7.5/12.5": ("Y", 7.5, 12.5)}
    r = analyse(d, 2., {"f": v}, cf); e = .02; q = []
    P0, T, W, E = fill(d)
    for sg in (1, -1): d2 = dict(d); d2["x"] = x + sg * e * v[0, :, :2]; q.append(analyse(d2, 2., {}, cf))
    for n in cf: print(f"test {n}: formula {r[n]['f']:.3f} %/mm, moved mesh {(q[0][n]['Z'] - q[1][n]['Z']) / (2 * e) / r[n]['Z'] * 100:.3f} %/mm")
    d = dict(np.load("state_E8_P0_L400_t0.15.npz")); u = analyse(d, 1., {}, {"across 7.5/12.5": ("X", 7.5, 12.5)})["across 7.5/12.5"]["Z"]; print(f"uniform block Z {u:.4f}; infinite half space {(1/5 - 1/20) / np.pi:.4f} (block edges raise it)")
if __name__ == "__main__":
    t = time.time()
    if sys.argv[1] == "test": test()
    else:
        fs = [f for f in glob.glob("state_*.npz") if "L400_t0.15" in f]; J = [(f, float(c)) for c in sys.argv[2:] for f in fs]
        with ProcessPoolExecutor(6) as ex: R = sorted(ex.map(one, J), key=lambda r: (r["c"], r["E"], r["P"]))
        json.dump(R, open("fluid_signal.json", "w"), indent=1)
        for c in sorted({r["c"] for r in R}):
            print(f"\ncontrast {c}: change in reading, % per mm of press, tube open (clamped)"); S = [r for r in R if r["c"] == c and (r["E"], r["P"]) in ((4, 0), (4, 5), (8, 0), (8, 5), (8, 10), (12, 0), (12, 15))]; print(" " * 16 + "  ".join(f"E{r['E']:.0f} P{r['P']:.0f}".rjust(13) for r in S))
            for n in CONF: print(n.ljust(16) + "  ".join(f"{r['res'][n]['open']:6.2f}({r['res'][n]['clamped']:5.2f})" for r in S) + "   Z0: " + " ".join(f"{r['res'][n]['Z']:.4f}" for r in S if r["E"] == 8))
    print(round(time.time() - t), "s")
