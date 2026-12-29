"""Head-to-head comparison at the fixed-target merger (J = 0.75) for the two chains:
  ball  : neighbourhood sum of the walk series in the joint space (sparse solve), depth d
  ed    : exact diagonalisation of the full ring of L sites with the leads eliminated exactly
  time  : propagation of the return amplitude to time T and windowed Fourier transform
usage: python3 benchmark_methods.py ball|ed|time [args]"""
import sys, time, numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import spsolve, expm_multiply
from scipy.integrate import simpson
J, g, V, E = 0.75, 1.6394722115624436, 5.3480533119368605, -0.5596545525425474
v = np.sqrt(4 - E * E); r2 = np.sqrt(2.0)
def tmoves(S):
    for j in S:
        for d in (1, -1):
            if j + d not in S: yield (S - {j}) | {j + d}
def ball(U, depth):
    t0 = time.perf_counter(); idx = {(0, frozenset({0})): 0}; fr = [(0, frozenset({0}))]
    def nbrs(l, S):
        if l == 0:
            yield (1, S), r2
            if S != frozenset({0}): yield (0, S ^ {0}), g
        else:
            yield (l + 1, S), 1.0; yield (l - 1, S), (r2 if l == 1 else 1.0)
        for S2 in tmoves(S): yield (l, S2), J
    for _ in range(depth):
        nf = []
        for z in fr:
            for w, _ in nbrs(*z):
                if w not in idx: idx[w] = len(idx); nf.append(w)
        fr = nf
    n = len(idx); rows, cols, vals = [], [], []
    for (l, S), i in idx.items():
        d = 8 * len(S) - U * sum(1 for j in S if j + 1 in S) - E
        if l == 0: d -= V + (1.5 * g if 0 in S else 0)
        rows.append(i); cols.append(i); vals.append(d)
        for w, a in nbrs(l, S):
            if w in idx: rows.append(i); cols.append(idx[w]); vals.append(-a)
    M = sp.csc_matrix((vals, (rows, cols)), shape=(n, n)); b = np.zeros(n); b[0] = g
    F = b @ spsolve(M, b); return 1j * v / (1j * v + V + F), n, time.perf_counter() - t0
def ed(U, L):
    t0 = time.perf_counter(); N = 1 << L
    occ = np.array([[(s >> j) & 1 for j in range(L)] for s in range(N)]); ntot = occ.sum(1)
    bonds = sum(occ[:, j] * occ[:, (j + 1) % L] for j in range(L)); H = np.diag(8.0 * ntot - U * bonds)
    for s in range(N):
        for j in range(L):
            k = (j + 1) % L
            if occ[s, j] != occ[s, k]: H[s ^ (1 << j) ^ (1 << k), s] -= J
    e, S = np.linalg.eigh(H); X = np.zeros((N, N)); X[np.arange(N) ^ 1, np.arange(N)] = 1
    Wt = -(V * np.eye(N) + g * (S.T @ X @ S) + 1.5 * g * ((S.T * occ[:, 0]) @ S))
    G = np.empty(N, complex); G[0] = -1j / v; w = E - e[1:]; G[1:] = -1 / np.sqrt(w * w - 4)
    rhs = np.zeros(N, complex); rhs[0] = 1
    return np.linalg.solve(np.eye(N) - G[:, None] * Wt, rhs)[0], N, time.perf_counter() - t0
def timedomain(U, T, depth=9, dt=0.025):
    t0 = time.perf_counter(); idx = {frozenset(): 0}; fr = [frozenset()]
    for _ in range(depth):
        nf = []
        for S in fr:
            for S2 in [S ^ {0}] + list(tmoves(S)):
                if S2 not in idx: idx[S2] = len(idx); nf.append(S2)
        fr = nf
    n = len(idx); HT = sp.lil_matrix((n, n)); X = sp.lil_matrix((n, n)); n0 = np.zeros(n)
    for S, i in idx.items():
        HT[i, i] = 8 * len(S) - U * sum(1 for j in S if j + 1 in S); n0[i] = 0 in S
        for S2 in tmoves(S):
            if S2 in idx: HT[idx[S2], i] = -J
        if S ^ {0} in idx: X[idx[S ^ {0}], i] = 1
    W = -(V * sp.identity(n) + g * X + 1.5 * g * sp.diags(n0))
    Xm = int(2 * T + 30); Mx = 2 * Xm + 1
    hop = sp.diags([-np.ones(Mx - 1), -np.ones(Mx - 1)], [1, -1]); P0 = sp.lil_matrix((Mx, Mx)); P0[Xm, Xm] = 1
    H = (sp.kron(hop, sp.identity(n)) + sp.kron(sp.identity(Mx), HT.tocsr()) + sp.kron(P0.tocsr(), W.tocsr())).tocsr()
    psi = np.zeros(Mx * n, complex); psi[Xm * n] = 1; nt = int(T / dt) + 1
    out = expm_multiply(-1j * H, psi, start=0, stop=T, num=nt, endpoint=True); Gt = out[:, Xm * n]; ts = np.linspace(0, T, nt)
    GE = -1j * simpson(np.exp(1j * E * ts) * Gt * np.cos(np.pi * ts / (2 * T)) ** 2, x=ts)
    return 1j * v * GE, Mx * n, time.perf_counter() - t0
if __name__ == "__main__":
    mode = sys.argv[1]; args = [int(a) for a in sys.argv[2:]]
    f = dict(ball=ball, ed=ed, time=timedomain)[mode]
    for a in args:
        for U in (1.0, 6.5):
            t, n, sec = f(U, a); print(f"{mode} {a} U={U} t= {t.real:+.13f} {t.imag:+.13f} dim {n} seconds {sec:.2f}", flush=True)
