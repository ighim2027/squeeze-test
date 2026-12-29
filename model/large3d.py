"""Full 3D press with large movements. This replaces the small-movement model for every number in the proposal.

A quarter of the gel (mirror planes x = 0 and y = 0): neo-Hookean rubber that keeps its volume, six channels held at the bottle's
pressure, a latex sheet stuck to the top and sides, a frictionless round tip (10 mm wide, 1 mm rounded edge) pushed straight down.
Same materials and same 2D slice as squeeze2d.py, but swept along the channels and solved again at every depth.
Impedance is then solved from scratch on the bent shape. Units: mm, kPa, mN.   Coordinates: x across, z up, y along the channels."""
import numpy as np, scipy.sparse as sp, squeeze2d as s2, fluid_signal as fs, pypardiso, time, sys, types
from squeeze2d import MM, D, W
YE = np.array([0, 1.25, 2.5, 3.75, 5, 6.25, 7.75, 9.75, 12.5, 16.5, 22, 30, 45.])      # element edges along the channels
LV = np.zeros((3, 3, 3)); LV[0, 1, 2] = LV[1, 2, 0] = LV[2, 0, 1] = 1; LV[0, 2, 1] = LV[2, 1, 0] = LV[1, 0, 2] = -1
g3 = np.array([-.774596669241483, 0, .774596669241483]); w3 = np.array([5, 8, 5]) / 9; LN = np.stack([g3 * (g3 - 1) / 2, g3 * (g3 + 1) / 2, 1 - g3 * g3], 1); LD = np.stack([g3 - .5, g3 + .5, -2 * g3], 1); L1 = np.stack([(1 - g3) / 2, (1 + g3) / 2], 1)
def both_halves(m, channels):
    """Joins a half slice to its mirror image, for presses that miss the center line."""
    n, c = m.n, m.np1; on = m.X[:, 0] < 1e-9; f = np.zeros(n, int); cr_, md = np.arange(c), np.arange(c, n); c2, m2 = cr_[~on[:c]], md[~on[c:]]; C = c + len(c2); a = np.r_[cr_, C + md - c]; f[on] = a[on]; f[c2] = c + np.arange(len(c2)); f[m2] = C + (n - c) + np.arange(len(m2)); N = C + (n - c) + len(m2)
    o = types.SimpleNamespace(n=N, np1=C, M=m.M, N=m.N, sN=m.sN, sD=m.sD, gw=m.gw, Gt=m.Gt, a=a, f=f, half=m); X = np.zeros((N, 2)); X[a] = m.X; X[f] = m.X * [-1, 1]; X[a] = m.X; o.X = X; o.T = np.concatenate([a[m.T], f[m.T][:, [0, 2, 1, 5, 4, 3]]]); q, t = s2.QP.T; l = 1 - q - t
    dN = np.stack([np.stack([1 - 4 * l, 4 * q - 1, 0 * q, 4 * (l - q), 4 * t, -4 * t], 1), np.stack([1 - 4 * l, 0 * q, 4 * t - 1, -4 * q, 4 * q, 4 * (l - t)], 1)], 2); J = np.einsum("qad,eai->eqid", dN, X[o.T]); o.w = np.linalg.det(J) * s2.QW; o.G = np.einsum("qad,eqdi->eqai", dN, np.linalg.inv(J)); assert o.w.min() > 0
    o.edges3 = lambda e: e; o.loops = [a[m.edges3(l)] for l in m.loops] + [f[m.edges3(l)] for l in m.loops]; o.top = np.concatenate([a[m.edges3(m.top)], f[m.edges3(m.top)]]); o.mem = np.concatenate([a[m.mem], f[m.mem]]); o.mL = np.linalg.norm(np.einsum("qa,eai->eqi", m.sD, X[o.mem]), axis=2); return o, channels + [(-x, d) for x, d in channels]
class Gel:
    def __init__(s, h=1.6, channels=s2.CH, latex=(400., .15), ye=YE, edge=1., full=False, x0=0.):
        m = s.m = s2.Model(h, channels, latex); s.full, s.x0, s.sym = full, x0, 2 if full else 4
        if full: m, channels = both_halves(m, channels); s.m = m
        s.ch = channels; s.ye = ye; ny = len(ye) - 1; s.Y = np.sort(np.r_[ye, (ye[1:] + ye[:-1]) / 2]); n = s.n2 = m.n; nl = len(s.Y); s.nn = n * nl; s.nu = 3 * s.nn; s.np = m.np1 * (ny + 1); s.N = s.nu + s.np; s.edge = edge
        s.X = np.stack([np.tile(m.X[:, 0], nl), np.tile(m.X[:, 1], nl), np.repeat(s.Y, n)], 1); hy = np.diff(ye); lay = np.stack([2 * np.arange(ny), 2 * np.arange(ny) + 2, 2 * np.arange(ny) + 1], 1)
        sweep = lambda T: (lay[:, None, :, None] * n + T[None, :, None, :]).reshape(ny * len(T), -1)             # (layer, face) -> 3 line x k in-plane nodes
        T3 = sweep(m.T); s.T3 = T3; ne2 = len(m.T); P3 = (np.stack([np.arange(ny), np.arange(ny) + 1], 1)[:, None, :, None] * m.np1 + m.T[None, :, None, :3]).reshape(ny * ne2, 6)
        B = np.zeros((ny, ne2, 6, 3, 3, 6, 3)); B[..., :2] = np.einsum("tc,eqai->eqtcai", LN, m.G)[None]; B[..., 2] = (np.einsum("tc,qa->qtca", LD, m.N)[None, None] * (2 / hy)[:, None, None, None, None, None]); s.B = B.reshape(ny * ne2, 18, 18, 3)
        s.w = (m.w[None, :, :, None] * w3 * hy[:, None, None, None] / 2).reshape(ny * ne2, 18); s.Np = np.einsum("tc,qa->qtca", L1, m.M).reshape(18, 6)
        s.eu = (3 * T3[..., None] + np.arange(3)).reshape(len(T3), 54); s.ep = s.nu + P3; s.ed = np.concatenate([s.eu, s.ep], 1)
        f2 = lambda E: sweep(E); q9 = np.einsum("tc,qa->tqca", LN, m.sN).reshape(9, 9); s.q9 = q9; s.ds = np.einsum("tc,qa->tqca", LN, m.sD).reshape(9, 9); s.dt = np.einsum("tc,qa->tqca", LD, m.sN).reshape(9, 9); s.wq = np.einsum("t,q->tq", w3, m.gw).ravel()
        s.mem = f2(m.mem); s.mds = np.tile(np.tile(1 / m.mL, (1, 3)), (ny, 1)); s.mdt = np.repeat(2 / hy, len(m.mem))[:, None]; s.mw = s.wq * np.tile(np.tile(m.mL, (1, 3)), (ny, 1)) * np.repeat(hy / 2, len(m.mem))[:, None]
        s.wall = []; s.wsg = []
        for l, (cx, cd) in zip(m.loops, channels):
            f = f2(m.edges3(l)); x = s.X[f]; nrm = np.cross(np.einsum("qa,eai->eqi", s.ds, x), np.einsum("qa,eai->eqi", s.dt, x)); out = np.einsum("qa,eai->eqi", q9, x) - np.array([cx, D - cd, 0]); s.wall.append(f); s.wsg.append(np.sign((nrm * out).sum((1, 2))))
        s.wall = np.concatenate(s.wall); s.wsg = np.concatenate(s.wsg); s.du = lambda f: (3 * f[..., None] + np.arange(3)).reshape(len(f), 27)
        tf = f2(m.edges3(m.top)); s.tf = tf; x = s.X[tf]; ar = np.linalg.norm(np.cross(np.einsum("qa,eai->eqi", s.ds, x), np.einsum("qa,eai->eqi", s.dt, x)), axis=2) * s.wq; cw = np.zeros(s.nn); np.add.at(cw, tf, np.einsum("eq,qa->ea", ar, q9)); s.topn = np.unique(tf); r = np.hypot(s.X[s.topn, 0] - x0, s.X[s.topn, 2]); s.cn = s.topn[r < 8]; s.cw = cw[s.cn]
        fix = np.zeros(s.N, bool); X = s.X; fix[3 * np.where(X[:, 0] < (-1e9 if full else 1e-9))[0]] = True; fix[3 * np.where((X[:, 2] < 1e-9) | (X[:, 2] > ye[-1] - 1e-9))[0] + 2] = True; b = np.where(X[:, 1] < 1e-9)[0]
        for i in range(3): fix[3 * b + i] = True
        s.fix = fix; s.fr = np.where(~fix)[0]; new = np.full(s.N, -1); new[s.fr] = np.arange(len(s.fr)); s.nf = len(s.fr)
        # fixed sparsity: every entry knows its slot in the upper triangle
        s.groups = [s.ed, s.du(s.mem), s.du(s.wall), (3 * s.cn[:, None] + np.arange(3))]; keys = []; s.keep = []
        for d in s.groups:
            k = d.shape[1]; iu = np.triu_indices(k); r, c = new[d[:, iu[0]]], new[d[:, iu[1]]]; lo, hi = np.minimum(r, c), np.maximum(r, c); ok = (lo >= 0).ravel(); keys.append((lo.ravel()[ok].astype(np.int64) * s.nf + hi.ravel()[ok])); s.keep.append((iu, ok))
        keys.append(np.arange(s.nf, dtype=np.int64) * (s.nf + 1)); a = np.concatenate(keys); uq, s.slot = np.unique(a, return_inverse=True); s.slot = s.slot.astype(np.int32); s.split = np.cumsum([len(k) for k in keys])[:-1]; s.ja = (uq % s.nf).astype(np.int32); s.ia = np.searchsorted(uq // s.nf, np.arange(s.nf + 1)).astype(np.int32); s.nz = len(uq)
        s.ps = pypardiso.PyPardisoSolver(mtype=-2); s.ps.set_iparm(1, 1); s.ps.set_iparm(2, 2); s.ps.set_iparm(10, 8); s.ps.set_iparm(11, 1); s.ps.set_iparm(13, 1); s.first = True
    def tip(s, r): o = np.maximum(r - (5 - s.edge), 0) / s.edge; return s.edge * o ** 2 / 2, o, (o > 0) / s.edge
    def system(s, u, p, G, P, z, kap, tangent=True):
        U = u.reshape(-1, 3); x = s.X + U; F = np.einsum("eai,eqaj->eqij", U[s.T3], s.B, optimize=True); F[..., [0, 1, 2], [0, 1, 2]] += 1; J = np.linalg.det(F); Fi = np.linalg.inv(F); pq = p[s.ep - s.nu] @ s.Np.T; wJ = s.w * J; Kb = 2e3 * G; g = s.B @ Fi
        R = np.zeros(s.N); sm = lambda d, v: R.__iadd__(np.bincount(d.ravel(), v.ravel(), s.N)); Ru = G * np.einsum("eq,eqij,eqaj->eai", s.w, F, s.B, optimize=True) + np.einsum("eq,eqai->eai", s.w * (pq * J - G), g); sm(s.eu, Ru); sm(s.ep, (s.w * (J - 1 - pq / Kb)) @ s.Np); vals = []; J0 = J.min()
        if tangent:
            ne = len(F); K = np.zeros((ne, 60, 60)); gg = g.reshape(ne, 18, 54); BB = s.B.transpose(0, 2, 1, 3).reshape(ne, 18, 54); k1 = (BB * np.repeat(s.w * G, 3, 1)[:, None]) @ BB.transpose(0, 2, 1)
            A = np.swapaxes(gg * (s.w * (G - pq * J))[..., None], 1, 2) @ gg; Kuu = A.reshape(ne, 18, 3, 18, 3).transpose(0, 1, 4, 3, 2).reshape(ne, 54, 54) + np.swapaxes(gg * (wJ * pq)[..., None], 1, 2) @ gg
            for i in range(3): Kuu[:, i::3, i::3] += k1
            K[:, :54, :54] = Kuu; K[:, :54, 54:] = np.swapaxes(gg * wJ[..., None], 1, 2) @ s.Np; K[:, 54:, 54:] = -np.einsum("eq,qa,qb->eab", s.w / Kb, s.Np, s.Np, optimize=True); vals.append(K)
        f = s.mem; a = np.einsum("eq,qa,eai->eqi", s.mds, s.ds, x[f], optimize=True); b = np.einsum("qa,eai->eqi", s.dt, x[f]) * s.mdt[..., None]; aa, bb, ab = (a * a).sum(2), (b * b).sum(2), (a * b).sum(2); d = aa * bb - ab ** 2; A = bb[..., None] * a - ab[..., None] * b; Bv = aa[..., None] * b - ab[..., None] * a; Gt = s.m.Gt * s.mw
        sa = s.mds[..., None] * s.ds[None]; sb = s.mdt[..., None] * s.dt[None]; fa = a - A / d[..., None] ** 2; fb = b - Bv / d[..., None] ** 2; sm(s.du(f), np.einsum("eq,eqa,eqi->eai", Gt, sa, fa, optimize=True) + np.einsum("eq,eqa,eqi->eai", Gt, sb, fb, optimize=True))
        if tangent:
            I = np.eye(3); o = lambda p_, q_: p_[..., :, None] * q_[..., None, :]; d2 = (1 / d ** 2)[..., None, None]; d3 = (4 / d ** 3)[..., None, None]
            Haa = I - (bb[..., None, None] * I - o(b, b)) * d2 + o(A, A) * d3; Hbb = I - (aa[..., None, None] * I - o(a, a)) * d2 + o(Bv, Bv) * d3; Hab = -(2 * o(a, b) - o(b, a) - ab[..., None, None] * I) * d2 + o(A, Bv) * d3; e = lambda H, l, r: np.einsum("eq,eqa,eqij,eqb->eaibj", Gt, l, H, r, optimize=True).reshape(len(f), 27, 27); Kab = e(Hab, sa, sb); vals.append(e(Haa, sa, sa) + e(Hbb, sb, sb) + Kab + np.swapaxes(Kab, 1, 2))
        f = s.wall; xs = np.einsum("qa,eai->eqi", s.ds, x[f]); xt = np.einsum("qa,eai->eqi", s.dt, x[f]); nn = np.cross(xs, xt) * s.wsg[:, None, None]; C = np.bincount(s.du(f).ravel(), np.einsum("q,qa,eqi->eai", s.wq, s.q9, nn, optimize=True).ravel(), s.N); R -= P * C; s.C = C; s.V = s.sym * float(np.einsum("q,eq,eq->", s.wq, np.einsum("qa,ea->eq", s.q9, x[f][..., 0]), nn[..., 0]))
        if tangent:
            t1 = np.einsum("ijl,eql->eqij", LV, xt); t2 = np.einsum("ikj,eqk->eqij", LV, xs); K = np.einsum("q,e,qa,qb,eqij->eaibj", s.wq, s.wsg, s.q9, s.ds, t1, optimize=True) + np.einsum("q,e,qa,qb,eqij->eaibj", s.wq, s.wsg, s.q9, s.dt, t2, optimize=True); K = -P * K.reshape(len(f), 27, 27); vals.append((K + np.swapaxes(K, 1, 2)) / 2)
        force = 0.; Kc = np.zeros((len(s.cn), 3, 3))
        if z is not None:
            xc = x[s.cn] - np.array([s.x0, 0, 0]); r = np.maximum(np.hypot(xc[:, 0], xc[:, 2]), 1e-9); h0, h1, h2 = s.tip(r); gap = xc[:, 1] - z - h0; on = (gap > 0) & (r < 5 + s.edge); k = kap * s.cw * on; dl = .02; soft = gap < dl; q = k * np.where(soft, gap ** 2 / (2 * dl), gap - dl / 2); k = k * np.where(soft, gap / dl, 1.); er = np.stack([xc[:, 0] / r, 0 * r, xc[:, 2] / r], 1); dg = -h1[:, None] * er; dg[:, 1] = 1; sm(3 * s.cn[:, None] + np.arange(3), q[:, None] * dg); force = s.sym * q.sum(); s.contact = r[on].max() if on.any() else 0
            Ih = np.diag([1., 0, 1.]); E_ = er[:, :, None] * er[:, None]; Kc = k[:, None, None] * dg[:, :, None] * dg[:, None] - q[:, None, None] * (h2[:, None, None] * E_ + (h1 / r)[:, None, None] * (Ih - E_))
        vals.append(Kc)
        if not tangent: return R, None, force
        v = np.concatenate([K[:, iu[0], iu[1]].ravel()[ok] for K, (iu, ok) in zip(vals, s.keep)] + [np.zeros(s.nf)]); s.Jmin = J0; return R, np.bincount(s.slot, v, s.nz), force
    def lin(s, a, b):
        A = sp.csr_matrix((a, s.ja, s.ia), shape=(s.nf, s.nf)); s.ps.set_phase(12 if s.first else 22); s.first = False; b = np.asfortranarray(b)
        s.ps._call_pardiso(A, b); s.ps.set_phase(33); return s.ps._call_pardiso(A, b)
    def solve(s, u, p, E, P, z, hold=None, tol=2e-6, kap=None):
        """Newton steps to balance. hold = channel volume to keep (tube clamped); then P is found too."""
        G = E / 3; kap = kap or 60 * E
        back = 0; q = None
        for it in range(40):
            R, a, f = s.system(u, p, G, P, z, kap)
            if s.Jmin < .3:                                                          # gel turned inside out: not physical, so take back half the step
                back += 1
                if q is None or back > 8: raise RuntimeError("inverted")
                st /= 2; u = u - st * q[:s.nu]; p = p - st * q[s.nu:]; P = P - st * dP; continue
            r = np.abs(R[s.fr]).max(); dv = 0 if hold is None else hold - s.V
            if getattr(s, 'talk', 0): w = np.argmax(np.abs(R[s.fr])); print(f'      it {it} r {r:.2e} at dof {s.fr[w]} {"p" if s.fr[w]>=s.nu else s.X[s.fr[w]//3].round(1)} Jmin {s.Jmin:.3f} F {f:.2f}', flush=True)
            if r < tol * E and abs(dv) < 1e-4: s.its = it; return u, p, f, P
            b = -R[s.fr]
            if hold is None: d = s.lin(a, b[:, None])[:, 0]; dP = 0.
            else: X = s.lin(a, np.stack([b, s.C[s.fr]], 1)); c = s.sym * s.C[s.fr]; dP = (dv - c @ X[:, 0]) / (c @ X[:, 1]); d = X[:, 0] + dP * X[:, 1]
            q = np.zeros(s.N); q[s.fr] = d; st = min(1., .4 / max(1e-12, np.abs(q[:s.nu]).max())); u = u + st * q[:s.nu]; p = p + st * q[s.nu:]; P = P + st * dP
        raise RuntimeError(f"no convergence, residual {r:.1e}")
    def inflate(s, E, Pmm):
        m = s.m.half if s.full else s.m; u2 = np.zeros(2 * m.n); p2 = np.zeros(m.np1); P = Pmm * MM
        for q in np.linspace(0, P, max(1, int(np.ceil(P / E / .04))) + 1): u2, p2, _, _ = m.solve(u2, p2, E, q, None)
        if s.full: h = u2.reshape(-1, 2); u2 = np.zeros((s.n2, 2)); u2[s.m.f] = h * [-1, 1]; u2[s.m.a] = h; q2 = np.zeros(s.m.np1); q2[s.m.f[:m.np1]] = p2; q2[s.m.a[:m.np1]] = p2; p2 = q2
        U = np.zeros((s.nn, 3)); U[:, :2] = np.tile(u2.reshape(-1, 2), (len(s.Y), 1)); return U.ravel(), np.tile(p2, len(s.ye)), P
    def press(s, E, Pmm, depths=(.25, .5, .75, 1., 1.25, 1.5, 2., 2.5), clamped=False, verbose=False):
        """Swell the gel, find first touch, press to each depth. Returns force (mN), channel volume (mL) and shapes."""
        t = time.time(); u, p, P = s.inflate(E, Pmm); u, p, _, _ = s.solve(u, p, E, P, None); V0 = s.V; top = s.X[s.topn, 1] + u.reshape(-1, 3)[s.topn, 1]; near = np.hypot(s.X[s.topn, 0] - s.x0, s.X[s.topn, 2]) < 5; z0 = top[near].max(); out = dict(E=E, P=Pmm, d=[0.], F=[0.], V=[V0 / 1000], Pc=[Pmm], U=[u.copy()], bulge=z0 - D); du = dp = None; last = 0.
        hold = V0 if clamped else None
        def go(u, p, P, a, b, du, dp, lev=0):                               # press from depth a to b, halving the step if Newton fails
            for gu, gp in ([(u + du * (b - a), p + dp * (b - a))] if du is not None else []) + [(u, p)]:
                try: return s.solve(gu, gp, E, P, z0 - b, hold)
                except (RuntimeError, np.linalg.LinAlgError): pass
            if lev > 4: raise RuntimeError("press failed")
            c = (a + b) / 2; um, pm, _, Pm = go(u, p, P, a, c, du, dp, lev + 1); return go(um, pm, Pm, c, b, (um - u) / (c - a), (pm - p) / (c - a), lev + 1)
        for d in depths:
            un, pn, f, Pn = go(u, p, P, last, d, du, dp); du, dp = (un - u) / (d - last), (pn - p) / (d - last); u, p, P, last = un, pn, Pn, d; out["d"].append(d); out["F"].append(f); out["V"].append(s.V / 1000); out["Pc"].append(P / MM); out["U"].append(u.copy())
            if verbose: print(f"  d {d} F {f:.2f} mN V {s.V/1000:.4f} mL its {s.its} Jmin {s.Jmin:.3f} {time.time()-t:.0f}s", flush=True)
        return out
class Current:
    """Impedance between four pads at (+-5.5, +-5.5) mm around the tip, solved on the bent gel, with water of conductivity c inside the channels (gel = 1).
    pads = "slide": pads stay under the probe while the gel slides beneath them. pads = "stick": pads stay on the same bit of gel."""
    def __init__(s, g, a=5.5, b=5.5, rp=1.):
        s.g = g; m = g.m; d = dict(x=m.X, T=m.T, loops=[m.edges3(l) for l in m.loops]); P, T, s.W, s.E = fs.fill(d); s.n = len(P); nl = len(g.Y); ne = len(T); s.a, s.b, s.rp = a, b, rp; lo = np.arange(nl - 1)[:, None, None] * s.n + T[None]; s.T = np.concatenate([lo, lo + s.n], 2).reshape(-1, 6); s.sw = np.tile(s.W, nl - 1)
        q, w = np.array([[1/6, 1/6], [2/3, 1/6], [1/6, 2/3]]), np.array([-1, 1]) / 3 ** .5; N = []; dN = []
        for r, t in q:
            for z in w:
                L_ = np.array([1 - r - t, r, t]); dL = np.array([[-1, -1], [1, 0], [0, 1.]]); A, B_ = (1 - z) / 2, (1 + z) / 2; dN.append(np.r_[np.c_[dL * A, -L_ / 2], np.c_[dL * B_, L_ / 2]])
        s.dN = np.array(dN); e = m.edges3(m.top); e2 = np.concatenate([e[:, [0, 2]], e[:, [2, 1]]]); lo = np.arange(nl - 1)[:, None, None] * s.n + e2[None]; s.F = np.concatenate([lo, lo + s.n], 2).reshape(-1, 4); s.xr = np.stack([np.tile(P[:, 0], nl), np.tile(P[:, 1], nl), np.repeat(g.Y, s.n)], 1)
        gp = [(x, y) for x in (-.8611, -.34, .34, .8611) for y in (-.8611, -.34, .34, .8611)]; gw = {.8611: .3479, .34: .6521}; s.fN = np.array([[(1 - x) * (1 - y), (1 + x) * (1 - y), (1 - x) * (1 + y), (1 + x) * (1 + y)] for x, y in gp]) / 4; s.fw = np.array([gw[abs(x)] * gw[abs(y)] for x, y in gp]); s.fx = np.array([[-(1 - y), 1 - y, -(1 + y), 1 + y] for x, y in gp]) / 4; s.fy = np.array([[-(1 - x), -(1 + x), 1 - x, 1 + x] for x, y in gp]) / 4
        s.solver = pypardiso.PyPardisoSolver(mtype=2); N_ = s.n * nl; s.N = N_; x0 = s.xr[:, 0] < 1e-9; y0 = s.xr[:, 2] < 1e-9
        if g.full: x0 = np.arange(N_) == 0
        s.free = {"even": np.where(~x0)[0], "odd": np.where(~x0 & ~y0)[0]}
    def z(s, U, c=2., pads="slide"):
        g = s.g; u = U.reshape(-1, 3).reshape(len(g.Y), g.n2, 3); x3 = (g.X.reshape(len(g.Y), g.n2, 3) + u); X = np.concatenate([s.E @ q for q in x3]); J = np.einsum("qad,eai->eqid", s.dN, X[s.T], optimize=True); det = np.linalg.det(J); s.minJ = det.min(); G = np.einsum("qad,eqdi->eqai", s.dN, np.linalg.inv(J), optimize=True); sg = np.where(s.sw, c, 1.)
        K = np.einsum("eq,eqai,eqbi->eab", np.abs(det) / 6 * sg[:, None], G, G, optimize=True); A = sp.csr_matrix((K.ravel(), (np.repeat(s.T, 6, 1).ravel(), np.tile(s.T, (1, 6)).ravel())), shape=(s.N, s.N)); xf = X[s.F]; da = np.linalg.norm(np.cross(np.einsum("qa,eai->eqi", s.fx, xf), np.einsum("qa,eai->eqi", s.fy, xf)), axis=2) * s.fw; pos = np.einsum("qa,eai->eqi", s.fN, xf if pads == "slide" else s.xr[s.F])
        one = lambda a: (lambda w: np.bincount(s.F.ravel(), np.einsum("eq,qa->ea", w, s.fN).ravel(), s.N) / w.sum())(da * np.exp(-((pos[..., 0] - a) ** 2 + (pos[..., 2] - s.b) ** 2) / s.rp ** 2)); f = one(g.x0 + s.a); out = 0.
        if g.full: f = (f - one(g.x0 - s.a)) / 2 ** .5
        for k, sgn in (("even", 1), ("odd", -1)):
            fr = s.free[k]; M = sp.triu(A[fr][:, fr], format="csr"); M.sort_indices(); s.solver.set_phase(13); v = s.solver._call_pardiso(M, f[fr][:, None]); s.solver.free_memory(everything=True); out += sgn * float(f[fr] @ v[:, 0])
        return out
def glued_disc(g, E, Pmm):
    """Same question as the old model: stiffness for a tiny push by a flat 10 mm disc on the swollen shape. Used to check the two codes against each other."""
    u, p, P = g.inflate(E, Pmm); _, a, _ = g.system(u, p, E / 3, P, None, 60 * E); X = g.X[g.topn]; c = g.topn[np.hypot(X[:, 0], X[:, 2]) <= 5.01]; new = np.full(g.N, -1); new[g.fr] = np.arange(g.nf); dof = new[3 * c + 1]; big = 1e7; a = a.copy(); a[g.ia[dof]] += big; b = np.zeros(g.nf); b[dof] = -big; q = g.lin(a, b[:, None])[:, 0]
    return 4 * float(big * (1 + q[dof]) @ np.ones(len(dof)))
if __name__ == "__main__":
    t = time.time(); g = Gel(float(sys.argv[1]) if len(sys.argv) > 1 else 2.2); print("unknowns", g.nf, "entries", g.nz, round(time.time() - t, 1), "s", flush=True); r = g.press(8., 0., depths=(.05, .1), verbose=True); print("slope", (r["F"][2] - r["F"][1]) / .05)
