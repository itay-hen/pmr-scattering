"""Independent dense check of the operating points quoted in the paper.

Shares no code with uPMR.  The full target ring is diagonalised and the
projectile leads are eliminated exactly, with no retained-state projection and
no path expansion:  phi = |vac> + G(E - H_T) W phi,  t = <vac|phi>,
G = -i/v in the elastic channel and -1/sqrt(w^2-4) in closed channels.

usage: python3 dense_check.py L [fold]
"""
import sys, numpy as np
from scipy.optimize import brentq

L = int(sys.argv[1]); FOLD = len(sys.argv) > 2
N = 1 << L
occ = np.array([[(s >> j) & 1 for j in range(L)] for s in range(N)])
ntot = occ.sum(1)
bonds = sum(occ[:, j] * occ[:, (j + 1) % L] for j in range(L))
hop = np.zeros((N, N))
for s in range(N):
    for j in range(L):
        k = (j + 1) % L
        if occ[s, j] != occ[s, k]:
            hop[s ^ (1 << j) ^ (1 << k), s] += 1.0
X0 = np.zeros((N, N))
for s in range(N):
    X0[s ^ 1, s] = 1.0
n0 = occ[:, 0].astype(float)
_cache = {}

def target(U, J):
    if (U, J) not in _cache:
        if len(_cache) > 3: _cache.clear()
        e, S = np.linalg.eigh(np.diag(8.0 * ntot - U * bonds) - J * hop)
        assert abs(e[0]) < 1e-9 and e[1] > 8 - 2 * J - 1e-9
        _cache[(U, J)] = (e, S, S.T @ X0 @ S, (S.T * n0) @ S)
    return _cache[(U, J)]

def t_amp(U, g, V, J, E):
    e, S, Xt, nt = target(U, J)
    G = np.empty(N, complex)
    G[0] = -1j / np.sqrt(4 - E * E)
    w = E - e[1:]
    G[1:] = -1 / np.sqrt(w * w - 4)
    Wt = -(V * np.eye(N) + g * Xt + 1.5 * g * nt)
    rhs = np.zeros(N, complex); rhs[0] = 1
    return np.linalg.solve(np.eye(N) - G[:, None] * Wt, rhs)[0]

def u_of(g, V, J, E):
    t = t_amp(1.0, g, V, J, E); return (t / (1j * (1 - t))).real
def w_of(g, V, J, E):
    t = t_amp(6.5, g, V, J, E); return (1j * (1 - t) / t).real

points = [  # label, J, E, g, V, quoted half delay difference
    ("E=0 merger",          0.9306341361690135, 0.0, 1.6924444599497641, 4.456277897956238, 10.470),
    ("fixed-target merger", 0.75, -0.5596545525425474, 1.6394722115624436, 5.3480533119368605, 14.891),
    ("upper, J=0.75",       0.75, 0.0, 2.0331109689169873, 4.243061519917134, 11.398),
    ("upper, J=0.895",      0.895, 0.0, 1.8491295571956172, 4.307876000010123, 9.947),
]
print("L,label,T1,R2,d1,d1_quoted", flush=True)
he = 1e-3
for lab, J, E, g, V, dq in points:
    t1, t2 = t_amp(1.0, g, V, J, E), t_amp(6.5, g, V, J, E)
    d1 = (u_of(g, V, J, E + he) - u_of(g, V, J, E - he) + w_of(g, V, J, E + he) - w_of(g, V, J, E - he)) / (2 * he)
    print(f"{L},{lab},{abs(t1)**2:.3e},{abs(t2-1)**2:.3e},{d1:.4f},{dq}", flush=True)

if FOLD:  # fold of the fixed pair in (g, E) at J = 0.75
    _, J, Ef, gf, Vf, _ = points[1]
    def Vrefl(g, E):
        c = Vf - 1.29576 * (g - gf)
        f = lambda V: u_of(g, V, J, E)
        grid = c + np.linspace(-0.6, 0.6, 25)
        vals = [f(V) for V in grid]
        idx = [i for i in range(24) if vals[i] * vals[i + 1] < 0 and abs(vals[i]) < 5]
        i = min(idx, key=lambda i: abs(grid[i] - c))
        return brentq(f, grid[i], grid[i + 1], xtol=1e-13)
    def F(g, E):
        return np.sqrt(4 - E * E) * w_of(g, Vrefl(g, E), J, E)
    h = 2e-3
    Fm, Fc, Fp = F(gf - h, Ef), F(gf, Ef), F(gf + h, Ef)
    print(f"F={Fc:.3e} F_g={(Fp-Fm)/(2*h):.3e} b_f={(Fp-2*Fc+Fm)/(2*h*h):.4f} [3.7698..3.7802]", flush=True)
    hE = 1e-4
    print(f"a_f={(F(gf, Ef+hE)-F(gf, Ef-hE))/(2*hE):.4f} [-1.0866..-1.0861]", flush=True)
    for dE in (0.03, -0.03):
        Fs = [F(g, Ef + dE) for g in np.linspace(gf - 0.2, gf + 0.2, 11)]
        print(f"dE={dE:+}: sign changes of F(g) = {int(np.sum(np.diff(np.sign(Fs)) != 0))}", flush=True)
