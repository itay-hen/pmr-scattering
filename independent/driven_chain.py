"""Photon-assisted scattering from a long chain with a periodically driven contact.
Gate modulation V(t) = V + 2 V1 cos(w t); the projectile is integrated out.  Shares no code with uPMR.

Unknowns: amplitudes at the origin, psi_n, on (sideband n) x (target vacuum + configurations
within `depth` moves of the contact).  With A_n = G_n^{-1} - W and G_n^{-1} = ginv(E + n w - H_T)
the inverse retarded local Green function of the projectile,
    A_n psi_n + V1 (psi_{n-1} + psi_{n+1}) = i v delta_{n0} |vac>.
The system is block tridiagonal in n and is solved by elimination from both ends (a matrix
continued fraction).  Sidebands are kept up to the threshold for capture of the projectile with
emission of a magnon, E + n w < Eth - margin, where the truncated target ceases to be adequate.

usage: python3 driven_chain.py small             compare with the dense full-space solver of driven.py
       python3 driven_chain.py chain <prefix>    48-site ring; writes <prefix>_*.csv and <prefix>.pdf
       python3 driven_chain.py figure <prefix>   redraws the figure from the csv files
"""
import sys, numpy as np
from concurrent.futures import ProcessPoolExecutor
from scipy.optimize import brentq, minimize_scalar
from target_space import ball

J, G0, V0, W0 = 0.75, 3.0, 0.5, 0.3          # hopping, contact (g, V) and drive frequency of the application
MARGIN, NDN = 0.05, 8

def ginv(y):
    y = np.asarray(y, float); out = np.empty(y.shape, complex)
    a = np.abs(y) < 2
    out[a] = 1j * np.sqrt(4 - y[a] ** 2); out[~a] = np.sign(y[~a]) * np.sqrt(y[~a] ** 2 - 4)
    return out

class Target:
    def __init__(self, U, J, depth, L=48):
        conf = ball(L, depth); idx = {c: i for i, c in enumerate(conf)}; n = len(conf)
        self.n = n; self.e = np.empty(n); self.S = np.zeros((n, n))
        by_m = {}
        for c in conf: by_m.setdefault(len(c), []).append(idx[c])
        for mm, ids in by_m.items():
            loc = {i: a for a, i in enumerate(ids)}; H = np.zeros((len(ids),) * 2)
            for i in ids:
                c = conf[i]; s = set(c)
                H[loc[i], loc[i]] = 8 * mm - U * sum(((j + 1) % L) in s for j in c)
                for j in c:
                    for k in ((j + 1) % L, (j - 1) % L):
                        if k not in s:
                            z = idx.get(tuple(sorted(s - {j} | {k})))
                            if z is not None: H[loc[z], loc[i]] = -J
            e, S = np.linalg.eigh(H); self.e[ids] = e; self.S[np.ix_(ids, ids)] = S
        self.X = np.zeros((n, n)); self.n0 = np.zeros(n)
        for i, c in enumerate(conf):
            self.n0[i] = 0 in c
            z = idx.get(tuple(sorted(set(c) ^ {0})))
            if z is not None: self.X[z, i] = 1

    def block(self, g, V, y):
        """A(y) = G^{-1}(y - H_T) - W on the vacuum and the excited configurations."""
        n = self.n; A = np.zeros((n + 1, n + 1), complex)
        A[0, 0] = ginv(np.array([y]))[0] + V; A[0, 1] = A[1, 0] = g
        A[1:, 1:] = (self.S * ginv(y - self.e)) @ self.S.T + V * np.eye(n) + g * self.X + 1.5 * g * np.diag(self.n0)
        return A

    def solve(self, g, V, V1, w, E, nup, ndn=NDN):
        m = self.n + 1; inv = {}
        for sgn, top in ((1, nup), (-1, ndn)):
            Si = np.zeros((m, m), complex)
            for k in range(top, 0, -1):
                Si = np.linalg.inv(self.block(g, V, E + sgn * k * w) - V1 * V1 * Si); inv[sgn * k] = Si
        A0 = self.block(g, V, E) - V1 * V1 * (inv.get(1, 0) + inv.get(-1, 0))
        b = np.zeros(m, complex); b[0] = 1j * np.sqrt(4 - E * E)
        x = {0: np.linalg.solve(A0, b)}
        for sgn, top in ((1, nup), (-1, ndn)):
            for k in range(1, top + 1): x[sgn * k] = -V1 * inv[sgn * k] @ x[sgn * (k - 1)]
        ns = np.arange(-ndn, nup + 1); t = np.array([x[n][0] for n in ns]); r = t.copy(); r[ndn] -= 1
        en = E + ns * w
        wt = np.where(abs(en) < 2, np.sqrt(np.clip(4 - en ** 2, 0, None)) / np.sqrt(4 - E * E), 0.0)
        return ns, t, r, wt

    def series(self, g, V, V1, w, E, nup, order, ndn=NDN):
        """Expansion in powers of V1.  Returns the amplitudes t_n summed through each order."""
        m = self.n + 1; ns = range(-ndn, nup + 1)
        inv = {n: np.linalg.inv(self.block(g, V, E + n * w)) for n in ns}
        b = np.zeros(m, complex); b[0] = 1j * np.sqrt(4 - E * E)
        zero = np.zeros(m, complex); x = {0: inv[0] @ b}; tot = dict(x); out = []
        for _ in range(order + 1):
            out.append(np.array([tot.get(n, zero)[0] for n in ns]))
            x = {n: -V1 * inv[n] @ (x.get(n - 1, zero) + x.get(n + 1, zero)) for n in ns}
            for n in ns: tot[n] = tot.get(n, zero) + x[n]
        return out

    def negatives(self, g, V, y):
        return int(np.sum(np.linalg.eigvalsh(self.block(g, V, y).real) < 0))

    def bound(self, g, V, lo, hi, N=300):
        """Energies in a spectral gap at which A(y) is singular: bound states of projectile and target."""
        ys = np.linspace(lo, hi, N); c = [self.negatives(g, V, y) for y in ys]
        return [brentq(lambda y: self.negatives(g, V, y) - 0.5 * (c[i] + c[i + 1]), ys[i], ys[i + 1], xtol=1e-12)
                for i in np.where(np.diff(c) != 0)[0]]

def nup_for(E, w, Eth): return int(np.floor((Eth - MARGIN - E) / w - 1e-12))
def total(o): return float(np.sum(o[3] * abs(o[1]) ** 2))
def flux(o): return float(np.sum(o[3] * (abs(o[1]) ** 2 + abs(o[2]) ** 2)))
def overlap(o1, o2):
    k = min(len(o1[1]), len(o2[1]))
    return np.sum(o1[3][:k] * (np.conj(o1[1][:k]) * o2[1][:k] + np.conj(o1[2][:k]) * o2[2][:k]))

def small():
    import driven
    g, V, w, V1, U = G0, V0, W0, 0.15, 6.5
    for L in (3, 4, 6):
        T = Target(U, J, 4 * L, L=L); worst = 0
        for E in np.linspace(-1.93, 1.93, 78):   # avoids sidebands exactly at a band edge
            a = T.solve(g, V, V1, w, E, 8); b = driven.floquet(L, U, J, g, V, V1, w, E, 8)
            worst = max(worst, np.max(abs(a[1] - b[1])))
        print(f"ring of {L} sites, {T.n + 1} target states: largest difference of sideband amplitudes {worst:.1e}")

# ---- 48-site ring -----------------------------------------------------------------------------
def _levels(a):
    U, depth = a; T = Target(U, J, depth); E0 = T.bound(G0, V0, -4.0, -2.0005, 80)
    Eth = 8 - 2 * J + E0[0]
    return U, depth, T.n, E0[0], Eth, T.bound(G0, V0, 2.0005, Eth - 1e-3)

def _spectrum(a):
    U, depth, V1, Es, Eth, extra = a; T = Target(U, J, depth); rows = []
    for E in Es:
        o = T.solve(G0, V0, V1, W0, E, (nup_for(E, W0, Eth) + extra) if V1 else 0, NDN if V1 else 0)
        rows.append((o, flux(o)))
    return rows

def _peak(a):
    U2, depth, V1, Eth, guess = a; T2 = Target(U2, J, depth)
    f = lambda E: -total(T2.solve(G0, V0, V1, W0, E, nup_for(guess, W0, Eth)))
    Es = np.linspace(guess - 0.03, guess + 0.01, 161); v = np.array([f(E) for E in Es]); i = int(v.argmin())
    r = minimize_scalar(f, bracket=(Es[i - 1], Es[i], Es[i + 1]), tol=1e-13)
    half = -r.fun / 2; lo = brentq(lambda E: -f(E) - half, Es[0], r.x); hi = brentq(lambda E: -f(E) - half, r.x, Es[-1])
    return depth, T2.n, V1, r.x, -r.fun, hi - lo

def chain(prefix):
    with ProcessPoolExecutor() as ex:
        # 1. spectrum outside the band: bound state below it, capture threshold, bound complexes in the gap
        print("levels: U depth states  E0  Eth  bound complexes in the gap")
        lev = {}
        for U, d, n, E0, Eth, Eb in ex.map(_levels, [(U, d) for U in (1.0, 6.5) for d in (8, 10, 12)]):
            lev[U, d] = (E0, Eth, Eb); print(f"  {U} {d} {n}  {E0:.8f}  {Eth:.8f}  " + " ".join(f"{x:.8f}" for x in Eb))
        Eth = min(lev[1.0, 12][1], lev[6.5, 12][1]); Eb = lev[6.5, 12][2]
        Us = np.round(np.arange(0, 6.601, 0.1), 3); scan = list(ex.map(_levels, [(U, 9) for U in Us]))
        with open(prefix + "_levels.csv", "w") as f:
            f.write("U,E0,Eth,Eb1,Eb2\n")
            for U, d, n, E0, Eth_, b in scan: f.write(f"{U},{E0:.8f},{Eth_:.8f}," + ",".join(f"{x:.8f}" for x in (b + [np.nan] * 2)[:2]) + "\n")
        # 2. spectra
        V1 = 0.15; Es = np.linspace(-1.98, 1.98, 1981)
        jobs = [(U, d, v, Es, Eth, x) for (U, d, v, x) in ((1.0, 9, V1, 0), (6.5, 9, V1, 0), (1.0, 9, 0, 0), (6.5, 9, 0, 0),
                                                        (1.0, 9, V1, 3), (6.5, 9, V1, 3))] + [(U, 11, V1, Es[::5], Eth, 0) for U in (1.0, 6.5)]
        S = list(ex.map(_spectrum, jobs))
        tot = lambda rows: np.array([total(o) for o, _ in rows])
        T1, T2, T1s, T2s = (tot(S[i]) for i in range(4))
        el1, el2 = (np.array([abs(o[1][NDN]) ** 2 for o, _ in S[i]]) for i in (0, 1))
        h = np.array([overlap(a[0], b[0]) for a, b in zip(S[0], S[1])]); hs = np.array([overlap(a[0], b[0]) for a, b in zip(S[2], S[3])])
        print(f"spectra at V1={V1}, w={W0}: flux deviation {max(abs(f - 1) for i in (0, 1) for _, f in S[i]):.1e}")
        print(f"  depth 9 against 11: largest change of total transmission {max(abs(T1[::5] - tot(S[6])).max(), abs(T2[::5] - tot(S[7])).max()):.1e}")
        print(f"  three more sidebands above the threshold rule: {max(abs(T1 - tot(S[4])).max(), abs(T2 - tot(S[5])).max()):.1e}")
        print(f"  largest weight in the highest retained sideband: {max(abs(o[1][-1]) ** 2 for i in (0, 1) for o, _ in S[i]):.1e}")
        print(f"  static: min |h| = {abs(hs).min():.5f}, max |T1-T2| = {abs(T1s - T2s).max():.5f}")
        i = int(abs(T1 - T2).argmax()); j = int(abs(h).argmin())
        print(f"  driven: max |T1-T2| = {abs(T1 - T2)[i]:.5f} at E={Es[i]:.3f};  min |h| = {abs(h)[j]:.5f} at E={Es[j]:.3f}")
        np.savetxt(prefix + "_spectra.csv", np.c_[Es, T1s, T2s, T1, T2, el1, el2, abs(hs), abs(h)], delimiter=",", fmt="%.10g",
                   header="E,T1_static,T2_static,T1_driven,T2_driven,T1_elastic,T2_elastic,h_static,h_driven", comments="")
        # 3. the one-photon resonance: depth, and dependence on the drive amplitude
        guess = Eb[0] - W0
        print("one-photon resonance of chain 2: depth states V1  E_peak  T_peak  FWHM")
        pk = list(ex.map(_peak, [(6.5, d, V1, Eth, guess) for d in (7, 9, 11, 13)] + [(6.5, 9, v, Eth, guess) for v in (0.025, 0.05, 0.075, 0.1, 0.2)]))
        for p in pk: print("  %d %d %.3f  %.8f  %.6f  %.3e" % p)
    Ep = pk[2][3]; T1o = Target(1.0, J, 11); T2o = Target(6.5, J, 11); nu = nup_for(Ep, W0, Eth)
    o1 = T1o.solve(G0, V0, V1, W0, Ep, nu); o2 = T2o.solve(G0, V0, V1, W0, Ep, nu); hh = abs(overlap(o1, o2))
    s1 = T1o.solve(G0, V0, 0, W0, Ep, 0, 0); s2 = T2o.solve(G0, V0, 0, W0, Ep, 0, 0); hh0 = abs(overlap(s1, s2))
    print(f"at E={Ep:.6f}: T1={total(o1):.5f} T2={total(o2):.5f}  direction error {0.5 * (1 - abs(total(o1) - total(o2))):.4f}"
          f"  |h|={hh:.4f}  optimal error {0.5 * (1 - np.sqrt(1 - hh * hh)):.4f}")
    print(f"   static: T1={total(s1):.5f} T2={total(s2):.5f}  direction error {0.5 * (1 - abs(total(s1) - total(s2))):.4f}"
          f"  |h|={hh0:.5f}  optimal error {0.5 * (1 - np.sqrt(1 - hh0 * hh0)):.4f}")
    print("   sideband weights of chain 2 (transmitted, reflected): " + "  ".join(
        f"{n:+d}: {wt * abs(t) ** 2:.4f}, {wt * abs(r) ** 2:.4f}" for n, t, r, wt in zip(*o2) if wt > 0))
    # 4. expansion in powers of the drive amplitude against the resummed solution
    T2d = Target(6.5, J, 9); ser = {}
    print("expansion in V1 (chain 2): largest error of the sideband amplitudes at orders 2, 4, 8, 16, 32")
    for E, v in ((0.0, 0.15), (1.60, 0.15), (Ep, 0.05), (Ep, 0.15)):
        nu = nup_for(E, W0, Eth); ex_ = T2d.solve(G0, V0, v, W0, E, nu)[1]
        ser[E, v] = [np.max(abs(s - ex_)) for s in T2d.series(G0, V0, v, W0, E, nu, 40)]
        print(f"  E={E:.4f} V1={v}: " + " ".join(f"{ser[E, v][q]:.1e}" for q in (2, 4, 8, 16, 32)))
    np.savetxt(prefix + "_series.csv", np.c_[np.arange(41), *[ser[k] for k in ser]], delimiter=",", fmt="%.6g",
               header="order," + ",".join(f"E{E:.4f}_V1{v}" for E, v in ser), comments="")
    figure(prefix)

def figure(prefix):
    """Draws <prefix>.pdf from the three csv files written by chain()."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    sc = np.genfromtxt(prefix + "_levels.csv", delimiter=",", skip_header=1)
    Es, T1s, T2s, T1, T2, el1, el2, hs, h = np.genfromtxt(prefix + "_spectra.csv", delimiter=",", skip_header=1).T
    with open(prefix + "_series.csv") as f: names = f.readline().strip().split(",")[1:]
    ser = np.genfromtxt(prefix + "_series.csv", delimiter=",", skip_header=1)
    Eb = sc[np.argmin(abs(sc[:, 0] - 6.5)), 3]
    plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6, "lines.linewidth": 1.0})
    fig, ax = plt.subplots(2, 2, figsize=(6.8, 4.6)); c1, c2 = "#0072B2", "#D55E00"
    a = ax[0, 0]
    a.fill_between(sc[:, 0], -2, 2, color="0.85", lw=0); a.fill_between(sc[:, 0], sc[:, 2], 4.2, color="0.93", lw=0)
    a.plot(sc[:, 0], sc[:, 3], "k"); a.plot(sc[:, 0], sc[:, 4], "k"); a.plot(sc[:, 0], sc[:, 2], "k:", lw=0.8)
    for U, c in ((1.0, c1), (6.5, c2)): a.axvline(U, color=c, lw=0.8, ls="--")
    a.set_ylim(1.5, 4.2); a.set_xlim(0, 6.6); a.set_xlabel("$U$"); a.set_ylabel("energy")
    a.text(2.6, 1.68, "band"); a.text(2.6, 3.83, "capture continuum"); a.text(0.03, 0.9, "(a)", transform=a.transAxes)
    a = ax[0, 1]
    a.plot(Es, T1s, color=c1, ls=":"); a.plot(Es, T2s, color=c2, ls=":"); a.plot(Es, T1, color=c1, label="$U_1=1$"); a.plot(Es, T2, color=c2, label="$U_2=6.5$")
    for n in (1, 2, 3, 4): a.axvline(Eb - n * W0, color="0.5", lw=0.5, ymin=0.92)
    a.set_xlabel("$E$"); a.set_ylabel("transmitted weight"); a.set_xlim(-2, 2); a.set_ylim(0, 1)
    a.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.1, 0.99)); a.text(0.03, 0.9, "(b)", transform=a.transAxes)
    b = a.inset_axes([0.2, 0.33, 0.42, 0.34]); z = (Es > 1.72) & (Es < 1.80)
    b.plot(Es[z], T2[z], color=c2); b.plot(Es[z], el2[z], color=c2, ls="--"); b.plot(Es[z], T1[z], color=c1)
    b.set_xlim(1.72, 1.80); b.set_ylim(0, 1); b.tick_params(labelsize=6); b.set_xticks([1.73, 1.76, 1.79])
    a = ax[1, 0]; sel = (Es > 0.7) & (Es < 1.98)
    a.semilogy(Es[sel], 1 - hs[sel], "k:", label="static"); a.semilogy(Es[sel], 1 - h[sel], "k", label="driven")
    a.set_xlabel("$E$"); a.set_ylabel("$1-|h|$"); a.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.1, 0.97)); a.text(0.03, 0.9, "(c)", transform=a.transAxes)
    a = ax[1, 1]
    for k, (nm, st) in enumerate(zip(names, ("-", "--", "-.", ":"))):
        E, v = nm[1:].split("_V1")
        a.semilogy(ser[:, 0], np.clip(ser[:, k + 1], 1e-17, None), "k", ls=st, label=f"$E={float(E):.2f}$, $V_1={v}$")
    a.set_ylim(1e-17, 1e4); a.set_xlim(0, 40); a.set_xlabel("order in $V_1$"); a.set_ylabel("error of amplitudes")
    a.legend(frameon=False, fontsize=6.5, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0), columnspacing=1.0); a.text(0.03, 0.9, "(d)", transform=a.transAxes)
    fig.tight_layout(); fig.savefig(prefix + ".pdf"); fig.savefig(prefix + ".png", dpi=150)

if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "chain": chain(sys.argv[2])
    elif len(sys.argv) > 2 and sys.argv[1] == "figure": figure(sys.argv[2])
    else: small()
