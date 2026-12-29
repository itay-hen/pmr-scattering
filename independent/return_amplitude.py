"""How much time does the physics need? Return amplitude by conventional propagation, then windowed Fourier transform
to t(E)= i v G(E), compared with the exact static amplitude (target-space form) on the same truncation."""
import numpy as np, scipy.sparse as sp, sys
from scipy.sparse.linalg import expm_multiply
J, g, V = 0.75, 1.6394722115624436, 5.3480533119368605
Ef = -0.5596545525425474
def tmoves(S):
    for j in S:
        for d in (1, -1):
            if j + d not in S: yield (S - {j}) | {j + d}, J
def configs(depth):
    idx = {frozenset(): 0}; fr = [frozenset()]
    for _ in range(depth):
        nf = []
        for S in fr:
            for S2 in [S ^ {0}] + [a for a, _ in tmoves(S)]:
                if S2 not in idx: idx[S2] = len(idx); nf.append(S2)
        fr = nf
    return idx
def build(U, depth):
    idx = configs(depth); n = len(idx)
    HT = sp.lil_matrix((n, n)); X = sp.lil_matrix((n, n)); n0 = np.zeros(n)
    for S, i in idx.items():
        HT[i, i] = 8 * len(S) - U * sum(1 for j in S if j + 1 in S); n0[i] = 0 in S
        for S2, k in tmoves(S):
            if S2 in idx: HT[idx[S2], i] = -k
        if S ^ {0} in idx: X[idx[S ^ {0}], i] = 1
    W = -(V * sp.identity(n) + g * X + 1.5 * g * sp.diags(n0))
    return HT.tocsr(), W.tocsr(), n
def exact_t(HT, W, E):
    e, S = np.linalg.eigh(HT.toarray()); y = E - e
    gi = np.where(abs(y) < 2, 1j * np.sqrt(np.clip(4 - y * y, 0, None)), np.sign(y) * np.sqrt(np.clip(y * y - 4, 0, None)))
    A = (S * gi) @ S.T - W.toarray(); b = np.zeros(len(e), complex); b[0] = 1j * np.sqrt(4 - E * E)
    return np.linalg.solve(A, b)[0]
for U in (1.0, 6.5):
    HT, W, n = build(U, 9)
    Tmax, dt = 400.0, 0.05; Xm = int(2 * Tmax + 30); M = 2 * Xm + 1
    hop = sp.diags([-np.ones(M - 1), -np.ones(M - 1)], [1, -1]); P0 = sp.lil_matrix((M, M)); P0[Xm, Xm] = 1
    H = (sp.kron(hop, sp.identity(n)) + sp.kron(sp.identity(M), HT) + sp.kron(P0.tocsr(), W)).tocsr()
    psi = np.zeros(M * n, complex); psi[Xm * n] = 1
    nt = int(Tmax / dt) + 1
    out = expm_multiply(-1j * H, psi, start=0, stop=Tmax, num=nt, endpoint=True)
    G = out[:, Xm * n]; ts = np.linspace(0, Tmax, nt)
    np.save("G_U%.1f.npy" % U, G)
    print("U=%.1f configs %d, joint dimension %d; |G(t)| at t=25,50,100,200,400:" % (U, n, M * n),
          " ".join("%.4f" % abs(G[int(T / dt)]) for T in (25, 50, 100, 200, 400)))
    Es = Ef + np.array([0, 0.002, 0.005, 0.01, 0.02, 0.05]); v = np.sqrt(4 - Es ** 2)
    ex = np.array([abs(exact_t(HT, W, E)) ** 2 for E in Es])
    print("  E-Ef:            ", " ".join("%9.3f" % x for x in Es - Ef)); print("  exact |t|^2:     ", " ".join("%9.6f" % x for x in ex))
    for T in (25, 50, 100, 200, 400):
        m = ts <= T; w = np.cos(np.pi * ts[m] / (2 * T)) ** 2
        GE = np.array([-1j * np.trapz(np.exp(1j * E * ts[m]) * G[m] * w, ts[m]) for E in Es])
        print("  T=%3d window |t|^2:" % T, " ".join("%9.6f" % x for x in abs(1j * v * GE) ** 2))
