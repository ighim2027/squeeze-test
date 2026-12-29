"""Simplified 2D model of the Squeeze Test: one slice across the six channels (plane strain, right half only).

Gel: neo-Hookean rubber that keeps its volume (E = 3G). Channels: holes filled with salt water at pressure P.
  open tube  = channel pressure stays P, so water can leave          (slow press)
  trapped    = each channel keeps its volume, so its pressure rises  (fast press, the most extreme case)
Latex wrap: thin rubber sheet stuck to the top and side. Base: gel stuck to the table. Tip: smooth, rigid, 10 mm wide.
Units: mm, kPa, so forces are in mN per mm of slice. Quadratic triangles for motion, linear for gel pressure (Taylor-Hood).
"""
import numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import splu
from scipy.spatial import Delaunay
W, D, R0, MM = 30., 35., 2., .133322
cr = lambda a, b: a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
CH = [(7, 6.5), (14, 6.5), (4, 14)]          # (x, depth) of the three right-hand channels
QP = np.array([[.445948490915965, .445948490915965], [.445948490915965, .108103018168070], [.108103018168070, .445948490915965],
               [.091576213509771, .091576213509771], [.091576213509771, .816847572980459], [.816847572980459, .091576213509771]]); QW = np.r_[[.223381589678011] * 3, [.109951743655322] * 3] / 2

def mesh(h=1., channels=CH, seed=0):
    """Triangles of size ~h near the tip and channels, ~2.2h far away. Returns corner points and triangles."""
    size = lambda p: h * np.clip(.75 + .055 * np.maximum(0, np.min([np.hypot(p[:, 0] - x, p[:, 1] - (D - d)) for x, d in channels] + [np.hypot(np.maximum(p[:, 0] - 5, 0), D - p[:, 1])], 0) - 2), .75, 2.2)
    ring = []; nr = max(12, int(round(2 * np.pi * R0 / (.75 * h))))
    for x, d in channels: t = 2 * np.pi * np.arange(nr) / nr; ring.append(np.stack([x + R0 * np.cos(t), D - d + R0 * np.sin(t)], 1))
    def side(a, b):
        a, b = np.array(a, float), np.array(b, float); L = np.hypot(*(b - a)); s = [0.]
        while s[-1] < L: s.append(s[-1] + size((a + (b - a) * min(s[-1] / L, 1))[None])[0])
        s = np.array(s) / s[-1]; return a + (b - a) * s[:-1, None]
    out = np.concatenate([side((0, D), (5, D)), side((5, D), (W, D)), side((W, D), (W, 0)), side((W, 0), (0, 0)), side((0, 0), (0, D))])
    fixed = np.concatenate([out] + ring); rng = np.random.default_rng(seed); hh = .75 * h
    gx, gy = np.meshgrid(np.arange(0, W, hh), np.arange(0, D, hh * .866)); gx[1::2] += hh / 2; p = np.stack([gx.ravel(), gy.ravel()], 1)
    clear = lambda p, m: (p[:, 0] > m) & (p[:, 0] < W - m) & (p[:, 1] > m) & (p[:, 1] < D - m) & np.all([np.hypot(p[:, 0] - x, p[:, 1] - (D - d)) > R0 + m for x, d in channels], 0)
    p = p[clear(p, .45 * hh)]; p = p[rng.random(len(p)) < (hh / size(p)) ** 2]
    def tri(P):
        T = Delaunay(P).simplices; c = P[T].mean(1); keep = np.all([np.hypot(c[:, 0] - x, c[:, 1] - (D - d)) > R0 * np.cos(np.pi / nr) for x, d in channels], 0)
        a = P[T]; A = cr(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]); keep &= np.abs(A) > 1e-9; T = T[keep]; A = A[keep]; T[A < 0] = T[A < 0][:, ::-1]; return T
    for it in range(60):                                         # spring relaxation toward the wanted size
        P = np.concatenate([fixed, p]); T = tri(P); e = np.unique(np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1), axis=0)
        v = P[e[:, 0]] - P[e[:, 1]]; L = np.hypot(*v.T); s = size(P[e].mean(1)); s *= 1.2 * np.sqrt((L ** 2).sum() / (s ** 2).sum()); F = np.maximum(s - L, 0)[:, None] * v / L[:, None]
        f = np.zeros_like(P); np.add.at(f, e[:, 0], F); np.add.at(f, e[:, 1], -F); q = p + .2 * f[len(fixed):]; ok = clear(q, .35 * hh); p = np.where(ok[:, None], q, p)
    P = np.concatenate([fixed, p]); return P, tri(P), nr

class Model:
    def __init__(s, h=1., channels=CH, latex=(400., .15)):
        P, T, nr = mesh(h, channels); e = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1); ue, inv, cnt = np.unique(e, axis=0, return_inverse=True, return_counts=True); inv = inv.ravel(); n = len(P); m = len(T)
        s.X = np.concatenate([P, P[ue].mean(1)]); s.T = np.concatenate([T, np.stack([inv[:m], inv[m:2 * m], inv[2 * m:]], 1) + n], 1); s.n, s.np1, s.m = len(s.X), n, m
        b = np.where(cnt == 1)[0]; mid = P[ue[b]].mean(1); s.loops = []                       # boundary edges, sorted by where they are
        for x, d in channels: s.loops.append(b[np.hypot(mid[:, 0] - x, mid[:, 1] - (D - d)) < R0 * 1.01])
        for l, (x, d) in zip(s.loops, channels):                                             # put channel-wall midpoints on the true circle
            c = np.array([x, D - d]); v = s.X[l + n] - c; s.X[l + n] = c + v * R0 / np.hypot(*v.T)[:, None]
        used = set(np.concatenate(s.loops)); top = b[mid[:, 1] > D - 1e-6]; side = b[mid[:, 0] > W - 1e-6]; s.ue = ue; s.top = top
        # geometry at quadrature points
        r, q = QP.T; l = 1 - r - q; N = np.stack([l * (2 * l - 1), r * (2 * r - 1), q * (2 * q - 1), 4 * l * r, 4 * r * q, 4 * q * l], 1); s.M = np.stack([l, r, q], 1)
        dN = np.stack([np.stack([1 - 4 * l, 4 * r - 1, 0 * r, 4 * (l - r), 4 * q, -4 * q], 1), np.stack([1 - 4 * l, 0 * r, 4 * q - 1, -4 * r, 4 * r, 4 * (l - q)], 1)], 2)
        J = np.einsum("qad,eai->eqid", dN, s.X[s.T]); det = np.linalg.det(J); assert det.min() > 0, "bad mesh"; s.w = det * QW; s.G = np.einsum("qad,eqdi->eqai", dN, np.linalg.inv(J)); s.N = N
        s.ed = np.empty((m, 12), int); s.ed[:, 0::2] = 2 * s.T; s.ed[:, 1::2] = 2 * s.T + 1; s.pd = 2 * s.n + T
        # channel area as a quadratic form 0.5 x'Ax (exact for curved edges)
        g = np.array([-.774596669241483, 0, .774596669241483]); gw = np.array([5, 8, 5]) / 9; sN = np.stack([g * (g - 1) / 2, g * (g + 1) / 2, 1 - g * g], 1); sD = np.stack([g - .5, g + .5, -2 * g], 1); C = np.einsum("q,qa,qb->ab", gw, sN, sD); C = (C - C.T) / 2
        s.A = []; s.edges3 = lambda k: np.stack([ue[k, 0], ue[k, 1], k + n], 1)
        for l, (x, d) in zip(s.loops, channels):
            E3 = s.edges3(l); a, c = s.X[E3[:, 0]] - [x, D - d], s.X[E3[:, 1]] - [x, D - d]; sg = np.sign(cr(a, c)); I = np.repeat(E3, 3, 1).ravel(); K = np.tile(E3, (1, 3)).ravel(); v = (sg[:, None] * C.ravel()).ravel()
            A = sp.csr_matrix((np.r_[v, -v], (np.r_[2 * I, 2 * I + 1], np.r_[2 * K + 1, 2 * K])), shape=(2 * s.n,) * 2); s.A.append((A + A.T) / 2)
        s.sN, s.sD, s.gw = sN, sD, gw; s.mem = s.edges3(np.concatenate([top, side])); s.Gt = latex[0] * latex[1]; s.mL = np.linalg.norm(np.einsum("qa,eai->eqi", sD, s.X[s.mem]), axis=2)
        s.cn = np.unique(s.edges3(top)); s.cn = s.cn[s.X[s.cn, 0] < 9]; E3 = s.edges3(top); w = np.zeros(s.n); np.add.at(w, E3, np.einsum("q,qa,eq->ea", gw, sN, np.linalg.norm(np.einsum("qa,eai->eqi", sD, s.X[E3]), axis=2))); s.cw = w[s.cn]
        fix = np.zeros(2 * s.n + n, bool); fix[2 * np.where(s.X[:, 0] < 1e-9)[0]] = True; bot = np.where(s.X[:, 1] < 1e-9)[0]; fix[2 * bot] = fix[2 * bot + 1] = True; s.free = ~fix
        s.area = lambda u: np.array([.5 * (y := (s.X.ravel() + u)) @ (A @ y) for A in s.A])
    def tip(s, x):                                                # tip profile above its flat face: flat to 4 mm, 1 mm rounded edge
        o = np.maximum(np.abs(x) - 4, 0); return o ** 2 / 2, o * np.sign(x), (o > 0) * 1.
    def system(s, u, p, G, P, z, kap):
        """Residual and tangent of the total energy. z = height of the tip face (None = no tip)."""
        U = u.reshape(-1, 2)[s.T]; F = np.einsum("eai,eqaj->eqij", U, s.G); F[..., 0, 0] += 1; F[..., 1, 1] += 1; J = np.linalg.det(F); Fi = np.linalg.inv(F); FT = np.swapaxes(Fi, 2, 3); pq = p[s.T[:, :3]] @ s.M.T
        S = G * (F - FT) + (pq * J)[..., None, None] * FT; B = s.G; g = np.einsum("eqaj,eqji->eqai", B, Fi)              # g = spatial shape gradients
        Ru = np.einsum("eq,eqij,eqaj->eai", s.w, S, B).reshape(-1, 12); wJ = s.w * J; Kb = 2e3 * G; Rp = np.einsum("eq,qa->ea", s.w * (J - 1 - pq / Kb), s.M)
        k1 = np.einsum("eq,eqaj,eqbj->eab", s.w * G, B, B); a2 = s.w * (G - pq * J); K = np.einsum("eq,eqaj,eqbi->eaibj", a2, g, g) + np.einsum("eq,eqai,eqbj->eaibj", wJ * pq, g, g); K[:, :, 0, :, 0] += k1; K[:, :, 1, :, 1] += k1; K = K.reshape(-1, 12, 12)
        Kup = np.einsum("eq,eqai,qb->eaib", wJ, g, s.M).reshape(-1, 12, 3); Kpp = -np.einsum("eq,qa,qb->eab", s.w / Kb, s.M, s.M); n = 2 * s.n; N = n + s.np1; R = np.zeros(N); np.add.at(R, s.ed, Ru); np.add.at(R, s.pd, Rp)
        row = [np.repeat(s.ed, 12, 1).ravel(), np.repeat(s.ed, 3, 1).ravel(), np.tile(s.pd, (1, 12)).ravel(), np.repeat(s.pd, 3, 1).ravel()]; col = [np.tile(s.ed, (1, 12)).ravel(), np.tile(s.pd, (1, 12)).ravel(), np.repeat(s.ed, 3, 1).ravel(), np.tile(s.pd, (1, 3)).ravel()]
        val = [K.ravel(), Kup.ravel(), Kup.ravel(), Kpp.ravel()]
        x = s.X + u.reshape(-1, 2); t = np.einsum("qa,eai->eqi", s.sD, x[s.mem]) / s.mL[..., None]; lam = np.linalg.norm(t, axis=2)      # latex: energy Gt/2 (lam^2 + lam^-2 - 2)
        d1 = s.Gt * (1 - lam ** -4); d2 = s.Gt * 4 * lam ** -6; ww = s.gw * s.mL; sB = s.sD[None] / s.mL[..., None]; np.add.at(R, 2 * s.mem[..., None] + np.arange(2), np.einsum("eq,eqi,eqa->eai", ww * d1, t, sB))
        Km = np.einsum("eq,eqa,eqb,eqi,eqj->eaibj", ww * d2, sB, sB, t, t); kk = np.einsum("eq,eqa,eqb->eab", ww * d1, sB, sB); Km[:, :, 0, :, 0] += kk; Km[:, :, 1, :, 1] += kk; dm = (2 * s.mem[..., None] + np.arange(2)).reshape(-1, 6)
        row.append(np.repeat(dm, 6, 1).ravel()); col.append(np.tile(dm, (1, 6)).ravel()); val.append(Km.ravel()); f = 0.
        if z is not None:
            c = s.cn; xc = x[c]; h0, h1, h2 = s.tip(xc[:, 0]); gap = xc[:, 1] - z - h0; on = (gap > 0) & (np.abs(xc[:, 0]) < 5.6); k = kap * s.cw * on; q = k * gap; f = q.sum()
            np.add.at(R, 2 * c + 1, q); np.add.at(R, 2 * c, -q * h1); row += [2 * c + 1, 2 * c, 2 * c, 2 * c + 1]; col += [2 * c + 1, 2 * c, 2 * c + 1, 2 * c]; val += [k, k * h1 ** 2 - q * h2, -k * h1, -k * h1]
        Kt = sp.csc_matrix((np.concatenate(val), (np.concatenate(row), np.concatenate(col))), shape=(N, N)); y = s.X.ravel() + u
        for A, Pi in zip(s.A, np.broadcast_to(P, len(s.A))): R[:n] -= Pi * (A @ y); Kt = Kt - Pi * sp.block_diag((A, sp.csr_matrix((s.np1, s.np1))), format="csc")
        return R, Kt, f
    def solve(s, u, p, E, P, z, kap=None, tol=1e-7):
        G = E / 3; kap = kap or 60 * E; n = 2 * s.n; fr = np.where(s.free)[0]; last = None
        for it in range(40):
            R, K, f = s.system(u, p, G, P, z, kap); r = np.abs(R[fr]).max(); lu = splu(K[fr][:, fr])
            if r < tol * E: return u, p, f, lu
            d = np.zeros(len(R)); d[fr] = -lu.solve(R[fr]); a = min(1., .6 / max(1e-12, np.abs(d[:n]).max())); u = u + a * d[:n]; p = p + a * d[n:]
        raise RuntimeError(f"no convergence, residual {r:.2e}")
    def tangent(s, u, p, E, P, z, lu, kap=None):
        """Small-wiggle stiffness of the tip (mN/mm per mm): open, one shared trapped volume, every channel trapped."""
        G = E / 3; kap = kap or 60 * E; n = 2 * s.n; fr = np.where(s.free)[0]; eps = 1e-5; R1 = s.system(u, p, G, P, z - eps, kap)[0]; R0_ = s.system(u, p, G, P, z + eps, kap)[0]; dR = (R1 - R0_) / (2 * eps); f1 = lambda v: s.system(v, p, G, P, z, kap)[2]
        y = s.X.ravel() + u; C = np.stack([np.r_[A @ y, np.zeros(s.np1)] for A in s.A], 1); X = lu.solve(np.c_[-dR[fr], C[fr]]); out = []; a0 = X[:, 0]; Y = X[:, 1:]; Cf = C[fr]
        for grp in ("open", "shared", "trapped"):
            if grp == "open": d = a0
            elif grp == "shared": c = Cf.sum(1); yy = Y.sum(1); d = a0 - yy * (c @ a0) / (c @ yy)
            else: d = a0 - Y @ np.linalg.solve(Cf.T @ Y, Cf.T @ a0)
            v = np.zeros(n + s.np1); v[fr] = d; fp, fm = s.system(u + eps * v[:n], p, G, P, z - eps, kap)[2], s.system(u - eps * v[:n], p, G, P, z + eps, kap)[2]; out.append((fp - fm) / (2 * eps) * 2)
        return out                                                # x2: both halves of the gel
def press(E, Pmm, h=1., depth=2.5, step=.25, latex=(400., .15), channels=CH, model=None, touch=.25, keep=False):
    """Inflate to Pmm (mmHg), bring the tip down 'touch' mm past first contact, wiggle (fast), then press 'depth' mm slowly with the tube open."""
    m = model or Model(h, channels, latex); u = np.zeros(2 * m.n); p = np.zeros(m.np1); P = Pmm * MM; kap = 60 * E; n = max(1, int(np.ceil(P / E / .04)))
    for q in np.linspace(0, P, n + 1): u, p, f, lu = m.solve(u, p, E, q, None)
    V0 = m.area(u).sum() * 2; t = m.X[m.cn] + u.reshape(-1, 2)[m.cn]; z0 = t[np.abs(t[:, 0]) < 5, 1].max(); res = dict(E=E, P=Pmm, bulge=z0 - D, area=V0, widen=np.sqrt(m.area(u) / m.area(0 * u)).tolist()); F = []; V = []
    for d in np.arange(0, depth + 1e-9, step) + touch:
        u, p, f, lu = m.solve(u, p, E, P, z0 - d); F.append(2 * f); V.append(m.area(u).sum() * 2)
        if d == touch: res["fast"] = m.tangent(u, p, E, P, z0 - d, lu); res["u0"] = u.copy()
    res.update(F=F, V=V, slow=(F[-1] - F[0]) / depth, out=V[0] - V[-1], end=m.tangent(u, p, E, P, z0 - d, lu)); res["u1"] = u
    if keep: res["model"] = m
    else: res.pop("u0"), res.pop("u1")
    return res
if __name__ == "__main__":
    import time; t = time.time()
    for h in (1.6, 1.0): 
        r = press(8, 10, h); print(f"h={h} slow {r['slow']:.3f} fast open/shared/trapped {np.round(r['fast'],3)} out {r['out']:.3f} mm2 bulge {r['bulge']:.3f} widen {np.round(r['widen'],3)} | {time.time()-t:.1f}s")
