"""Scattering from a periodically driven contact, V(t) = V + 2 V1 cos(w t).  Prototype.
Shares no code with uPMR.   usage: python3 driven.py [packet | resonance [E]]

Floquet form of the target-space equation: the projectile Green function is evaluated at the
photon-shifted energies E + n w - H_T, and the drive couples n to n +- 1.  Checks: flux
conservation over the open sidebands, the static limit, and (with 'packet') a direct
wave-packet simulation of the time-dependent Schroedinger equation.
"""
import sys, numpy as np, scipy.sparse as sp

def target(L, U, J):
    n = 1 << L
    occ = np.array([[(s >> j) & 1 for j in range(L)] for s in range(n)])
    m = occ.sum(1); bonds = sum(occ[:, j] * occ[:, (j + 1) % L] for j in range(L)) if L > 2 else occ[:, 0] * occ[:, 1]
    H = np.diag(8.0 * m - U * bonds)
    for s in range(n):
        for j in range(L if L > 2 else 1):
            k = (j + 1) % L
            if occ[s, j] != occ[s, k]: H[s ^ (1 << j) ^ (1 << k), s] -= J
    X0 = np.zeros((n, n))
    for s in range(n): X0[s ^ 1, s] = 1
    return H, X0, np.diag(occ[:, 0].astype(float))

def Gp(x):                      # retarded <0|(x - H_p)^{-1}|0> for the chain
    x = np.asarray(x, float); out = np.empty(x.shape, complex)
    a = np.abs(x) < 2
    out[a] = -1j / np.sqrt(4 - x[a] ** 2); out[~a] = np.sign(x[~a]) / np.sqrt(x[~a] ** 2 - 4)
    return out

def floquet(L, U, J, g, V, V1, w, E, nmax):
    H, X0, n0 = target(L, U, J); e, S = np.linalg.eigh(H); n = len(e)
    Wt = -(V * np.eye(n) + g * S.T @ X0 @ S + 1.5 * g * S.T @ n0 @ S)
    ns = np.arange(-nmax, nmax + 1); dim = len(ns) * n
    W = np.zeros((dim, dim)); G = np.empty(dim, complex)
    for a, nn in enumerate(ns):
        W[a*n:(a+1)*n, a*n:(a+1)*n] = Wt
        G[a*n:(a+1)*n] = Gp(E + nn * w - e)
        if a + 1 < len(ns):
            W[a*n:(a+1)*n, (a+1)*n:(a+2)*n] = -V1 * np.eye(n); W[(a+1)*n:(a+2)*n, a*n:(a+1)*n] = -V1 * np.eye(n)
    rhs = np.zeros(dim, complex); rhs[nmax * n] = 1
    x = np.linalg.solve(np.eye(dim) - G[:, None] * W, rhs)
    t = x[::n]; r = t.copy(); r[nmax] -= 1
    en = E + ns * w; op = np.abs(en) < 2
    v = np.sqrt(np.clip(4 - en ** 2, 0, None)); v0 = np.sqrt(4 - E * E)
    return ns, t, r, op, v / v0

def demo():
    L, U, J, g, V, E = 6, 6.5, .75, 1.6394722115624436, 5.3480533119368605, -0.3
    t0 = floquet(L, U, J, g, V, 0.0, .6, E, 3)[1][3]
    print(f"static limit t = {t0:.10f}")
    for V1, w in [(0.2, .6), (0.6, .6), (0.6, .35)]:
        for nmax in (4, 6, 8):
            ns, t, r, op, vr = floquet(L, U, J, g, V, V1, w, E, nmax)
            flux = np.sum(vr[op] * (abs(t[op]) ** 2 + abs(r[op]) ** 2))
            print(f"V1={V1} w={w} nmax={nmax}: flux with target in its ground state={flux:.12f}  T_n(open)=" + " ".join(f"{n}:{vr[i]*abs(t[i])**2:.6f}" for i, n in enumerate(ns) if op[i]))

def packet(L, U, J, g, V, V1, w, E, sk, M=1500, x0=-500.0, T=800.0):
    """Direct simulation on a small target with a long lead, against the Floquet prediction."""
    H, X0, n0 = target(L, U, J); nt = len(H); sites = np.arange(-M, M + 1); ns_ = len(sites)
    hop = sp.diags([-np.ones(ns_ - 1), -np.ones(ns_ - 1)], [1, -1])
    Hfree = sp.kron(hop, sp.eye(nt)) + sp.kron(sp.eye(ns_), sp.csr_matrix(H))
    P0 = sp.csr_matrix(([1.0], ([M], [M])), shape=(ns_, ns_))
    Wst = sp.kron(P0, sp.csr_matrix(-(V * np.eye(nt) + g * X0 + 1.5 * g * n0))); Wdr = sp.kron(P0, -sp.eye(nt))
    H0 = (Hfree + Wst).tocsr(); Wdr = Wdr.tocsr()
    k0 = np.arccos(-E / 2)
    psi_p = np.exp(1j * k0 * sites - (sites - x0) ** 2 * sk ** 2); psi_p /= np.linalg.norm(psi_p)
    psi = np.zeros(ns_ * nt, complex); psi[0::nt] = psi_p      # target state index 0 is the vacuum
    f = lambda s, y: -1j * (H0 @ y + 2 * V1 * np.cos(w * s) * (Wdr @ y))
    dt = 0.02; s = 0.0
    for _ in range(int(T / dt)):
        k1 = f(s, psi); k2 = f(s + dt/2, psi + dt/2 * k1); k3 = f(s + dt/2, psi + dt/2 * k2); k4 = f(s + dt, psi + dt * k3)
        psi += dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4); s += dt
    vac = psi[0::nt]; print(f"norm {np.linalg.norm(psi):.6f}  weight outside the elastic target state {1 - np.linalg.norm(vac)**2:.2e}")
    ks = np.linspace(0, np.pi, 6001)
    dens = abs(np.exp(-1j * np.outer(ks, sites)) @ np.where(sites > 20, vac, 0)) ** 2 / (2 * np.pi)
    # Floquet prediction averaged over the energy distribution of the incident packet
    kin = k0 + np.linspace(-4, 4, 81) * sk; wt = np.exp(-(kin - k0) ** 2 / (2 * sk ** 2)); wt /= wt.sum()
    pred = {}
    for kk, ww in zip(kin, wt):
        ns, t, r, op, vr = floquet(L, U, J, g, V, V1, w, -2 * np.cos(kk), 8)
        for i, n in enumerate(ns):
            if op[i]: pred[n] = pred.get(n, 0) + ww * vr[i] * abs(t[i]) ** 2
    print("sideband  transmitted weight: packet   Floquet")
    for n in sorted(pred):
        kn = np.arccos(-(E + n * w) / 2); sel = abs(ks - kn) < 0.1
        print(f"   {n:+d}      {np.trapezoid(dens[sel], ks[sel]):.5f}   {pred[n]:.5f}")

if __name__ == "__main__":
    U, J = 6.5, .75
    if len(sys.argv) > 1 and sys.argv[1] == "resonance":   # across a photon-assisted resonance of a 3-site ring
        packet(3, U, J, 3.0, 0.5, 0.15, 0.3, float(sys.argv[2]) if len(sys.argv) > 2 else 1.4845, 0.006, M=3000, x0=-1000.0, T=1800.0)
    else:
        demo()
        if len(sys.argv) > 1: packet(3, U, J, 1.6394722115624436, 5.3480533119368605, 0.6, .57, -0.3, 0.012)
