"""Tests of the divided-difference identities behind the target-space expansion.
Shares no code with uPMR.   usage: python3 divided_differences.py
1. phi(x)=1/sqrt((x-E)^2-4): divided differences, including confluent ones, three ways.
2. Walk series for phi(H_T) in the two-magnon sector against dense linear algebra.
3. Real-time Dyson series of a driven system with shifted and coincident nodes.
"""
import itertools, numpy as np, mpmath as mp
from scipy.linalg import expm
from scipy.integrate import solve_ivp
mp.mp.dps = 40
E = -0.5596545525425474

def dd_opitz(x):          # f[x_0..x_q] = [f(Z)]_{0q}, Z bidiagonal; valid for repeated nodes
    q = len(x); Z = mp.zeros(q)
    for i in range(q):
        Z[i, i] = mp.mpf(x[i]) - E
        if i + 1 < q: Z[i, i + 1] = 1
    return mp.inverse(mp.sqrtm(Z * Z - 4 * mp.eye(q)))[0, q - 1]

def dd_k(x, n=96):        # (-1)^q <0| prod_j (x_j + H_p - E)^{-1} |0>, trapezoid in k
    k = 2 * np.pi * np.arange(n) / n; p = np.ones(n)
    for xj in x: p = p / (xj - E - 2 * np.cos(k))
    return (-1) ** (len(x) - 1) * p.mean()

def dd_tau(x):            # integral over imaginary time of the PMR weights exp(-tau[x_0..x_q])
    q = len(x)
    def w(tau):
        Z = mp.zeros(q)
        for i in range(q):
            Z[i, i] = -tau * (mp.mpf(x[i]) - E)
            if i + 1 < q: Z[i, i + 1] = -tau
        # exp(-tau (x-E))[x_0..x_q] via Opitz, times the return amplitude I_0(2 tau) of the projectile
        return mp.expm(Z)[0, q - 1] * mp.besseli(0, 2 * tau)
    return mp.quad(w, [0, 1, 5, 20, 80])

print("1. divided differences of the lead Green function")
worst = 0
for x in [(6.5,), (6.5, 8.0), (6.5, 6.5), (6.5, 6.5, 6.5, 9.5), (8, 8, 8, 8, 8, 8), (6.5, 7.1, 9.5, 9.5, 16, 16, 22.3)]:
    a, b, c = dd_opitz(x), dd_k(x), dd_tau(x)
    worst = max(worst, abs(a - b) / abs(a), abs(a - c) / abs(a))
    print(f"   q={len(x)-1} nodes={x}  {mp.nstr(a,14)}  k-integral {b:.14g}  tau-integral {mp.nstr(c,14)}  times (-1)^q {'positive' if (-1)**(len(x)-1)*a>0 else 'NEGATIVE'}")
h = mp.mpf('1e-8'); f = lambda y: 1 / mp.sqrt((y - E) ** 2 - 4)
print("   confluent: f[x,x,x] vs f''(x)/2:", mp.nstr(dd_opitz((7, 7, 7)), 14), mp.nstr(mp.diff(f, 7, 2) / 2, 14))
print("   largest relative difference", mp.nstr(worst, 3))

print("2. walk series for phi(H_T), two magnons on a ring of 8 sites, U=6.5, J=0.75")
L, U, J = 8, 6.5, .75
conf = list(itertools.combinations(range(L), 2)); idx = {c: i for i, c in enumerate(conf)}
bound = np.array([(b - a) in (1, L - 1) for a, b in conf])
d = 16 - U * bound
K = np.zeros((len(conf),) * 2)
for i, c in enumerate(conf):
    for j in c:
        for k in ((j + 1) % L, (j - 1) % L):
            if k not in c: K[idx[tuple(sorted(set(c) - {j} | {k}))], i] = J
e, S = np.linalg.eigh(np.diag(d) - K)
exact = (S / np.sqrt((e - E) ** 2 - 4)) @ S.T
# count walks by end configuration and number of bound nodes; the weight depends only on the counts
src = idx[(0, 1)]; cnt = {(src, 1): 1.0}; total = np.zeros(len(conf)); cache = {}
for q in range(0, 61):
    for (z, nb), c in cnt.items():
        key = (nb, q + 1 - nb)
        if key not in cache: cache[key] = abs(dd_k((16 - U,) * key[0] + (16.0,) * key[1]))
        total[z] += c * cache[key]
    new = {}
    for (z, nb), c in cnt.items():
        for z2 in np.nonzero(K[:, z])[0]:
            k2 = (int(z2), nb + int(bound[z2])); new[k2] = new.get(k2, 0) + c * J
    cnt = new
    if q in (5, 10, 20, 40, 60): print(f"   order {q:2d}: largest error {abs(total - exact[:, src]).max():.2e}")
print("   all terms positive; confluent nodes with multiplicity up to", max(max(k) for k in cache))

print("3. real-time Dyson series, H(t) = D + V0 + V1 exp(i w t) + h.c., resonant drive")
D = np.array([0.0, 1.0, 1.0, 2.0]); w = 1.0; t = 1.3
V0 = np.zeros((4, 4), complex); V0[0, 1] = V0[1, 0] = .4; V0[1, 2] = V0[2, 1] = .3      # static
Vp = np.zeros((4, 4), complex); Vp[3, 0] = .5; Vp[2, 0] = .25                            # times exp(+i w t)
terms = [(V0, 0.0), (Vp, w), (Vp.conj().T, -w)]
def Hm(s): return np.diag(D) + V0 + Vp * np.exp(1j * w * s) + Vp.conj().T * np.exp(-1j * w * s)
sol = solve_ivp(lambda s, y: (-1j * Hm(s) @ y.reshape(4, 4)).ravel(), (0, t), np.eye(4, dtype=complex).ravel(), rtol=1e-12, atol=1e-13)
Uex = sol.y[:, -1].reshape(4, 4)
ddc = {}
def ddexp(nodes):
    key = tuple(sorted(np.round(nodes, 9)))
    if key not in ddc:
        q = len(key); Z = np.diag(-1j * t * np.array(key)) + np.diag(np.full(q - 1, -1j * t), 1)
        ddc[key] = expm(Z)[0, q - 1]
    return ddc[key]
Us = np.zeros((4, 4), complex); nwalks = 0; maxmult = 0
def rec(z, amp, y, shift, src, order):          # y_j = d_j + cumulative frequency; common factor exp(i t shift)
    global nwalks, maxmult
    nwalks += 1; maxmult = max(maxmult, max(np.unique(np.round(y, 9), return_counts=True)[1]))
    Us[z, src] += amp * np.exp(1j * t * shift) * ddexp(y)
    if order == QMAX: return
    for V, om in terms:
        for z2 in np.nonzero(V[:, z])[0]:
            rec(z2, amp * V[z2, z], y + [D[z2] + shift + om], shift + om, src, order + 1)
for QMAX in (4, 8, 11):
    Us[:] = 0; nwalks = 0
    for s in range(4): rec(s, 1.0, [D[s]], 0.0, s, 0)
    print(f"   order {QMAX:2d}: {nwalks} walks, largest error {abs(Us - Uex).max():.2e}")
print("   distinct node sets", len(ddc), " largest node multiplicity", maxmult)
