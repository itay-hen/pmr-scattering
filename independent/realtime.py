"""Feasibility: real-time return amplitude G(t)=<0,vac|exp(-iHt)|0,vac> as a PMR walk series
with divided differences of exp(-itx); walks grouped by (endpoint, multiset of diagonal energies)."""
import numpy as np, sys, time
from scipy.linalg import expm
import scipy.sparse as sp
from scipy.sparse.linalg import expm_multiply
J, U, g, V = 0.75, 6.5, 1.6394722115624436, 5.3480533119368605

def pairs(S): return sum(1 for j in S if j + 1 in S)
def etype(x, S): return (len(S), pairs(S), int(x == 0), int(x == 0 and 0 in S))
def energy(ty): n, p, a, b = ty; return 8 * n - U * p - a * V - 1.5 * g * b
def moves(x, S):
    yield (x + 1, S), 1.0
    yield (x - 1, S), 1.0
    for j in S:
        for d in (1, -1):
            if j + d not in S: yield (x, (S - {j}) | {j + d}), J
    if x == 0: yield (x, S ^ {0}), g
def lb(x, S): return max(abs(x), sum(abs(j) for j in S) + len(S))

def walk_classes(qmax):
    """per order q: dict multiset(tuple of type ids) -> summed product of K, for closed walks from (0,vac)."""
    tid = {}; types = []
    def T(ty):
        if ty not in tid: tid[ty] = len(types); types.append(ty)
        return tid[ty]
    start = (0, frozenset())
    out = []; nwalk = []
    # forward DP to depth q; closed walks of length q read at start. redo pruning per target q is costly:
    # instead keep everything with lb <= qmax - step, and read closed walks of every length at start.
    layer = {(start, (T(etype(*start)),)): (1.0, 1)}
    for step in range(0, qmax + 1):
        cl = {}; nw = 0
        for (st, ms), (w, c) in layer.items():
            if st == start: cl[ms] = cl.get(ms, 0.0) + w; nw += c
        out.append(cl); nwalk.append((nw, len(cl), len(layer)))
        if step == qmax: break
        nxt = {}
        for (st, ms), (w, c) in layer.items():
            for (x2, S2), k in moves(*st):
                if lb(x2, S2) > qmax - step - 1: continue
                key = ((x2, S2), tuple(sorted(ms + (T(etype(x2, S2)),))))
                o = nxt.get(key)
                nxt[key] = (w * k, c) if o is None else (o[0] + w * k, o[1] + c)
        layer = nxt
    return out, nwalk, np.array([energy(t) for t in types])

def dd_exp(X, z):
    """divided differences exp(z x)[x_0..x_q] for rows of X (Opitz, bidiagonal exponential)."""
    m, n = X.shape; mu = X.mean(axis=1)
    Z = np.zeros((m, n, n), complex)
    i = np.arange(n); Z[:, i, i] = z * (X - mu[:, None])
    Z[:, i[:-1], i[:-1] + 1] = 1.0
    # exp(zx)[..] = z^q * exp(y)[y_0..y_q] with y=z x ; superdiagonal 1 in y-variables
    F = expm(Z)
    return z ** (n - 1) * F[:, 0, n - 1] * np.exp(z * mu)

def coefficients(classes, en, t):
    c = []
    for q, cl in enumerate(classes):
        if not cl: c.append(0j); continue
        ms = np.array(list(cl.keys())); w = np.array(list(cl.values()))
        c.append((-1) ** q * np.sum(w * dd_exp(en[ms], -1j * t)))
    return np.array(c)

def ball(R):
    start = (0, frozenset()); idx = {start: 0}; fr = [start]; rows = []; cols = []; vals = []
    for d in range(R):
        nf = []
        for st in fr:
            for st2, k in moves(*st):
                if st2 not in idx: idx[st2] = len(idx); nf.append(st2)
        fr = nf
    for st, i in idx.items():
        for st2, k in moves(*st):
            if st2 in idx: rows.append(idx[st2]); cols.append(i); vals.append(k)
    n = len(idx); K = sp.csr_matrix((vals, (rows, cols)), shape=(n, n))
    D = np.array([energy(etype(*st)) for st in idx])
    return D, K

if __name__ == "__main__":
    qmax = int(sys.argv[1])
    t0 = time.time(); classes, nwalk, en = walk_classes(qmax)
    print("DP time %.1fs, energy types %d" % (time.time() - t0, len(en)))
    print("q  closed_walks  classes  dp_states")
    for q, a in enumerate(nwalk): print(q, *a)
    R = qmax // 2 + 1; D, K = ball(R); n = len(D); e0 = np.zeros(n, complex); e0[0] = 1
    print("reference ball depth", R, "states", n, " ||K||_1 =", abs(K).sum(axis=0).max())
    for t in (1.0, 2.0, 3.0, 4.0, 6.0, 8.0):
        t1 = time.time(); c = coefficients(classes, en, t); td = time.time() - t1
        # exact order-by-order coefficients from lambda on the unit circle
        N = 64; lam = np.exp(2j * np.pi * np.arange(N) / N)
        Gl = np.array([expm_multiply(-1j * t * (sp.diags(D) - l * K), e0)[0] for l in lam])
        cref = np.fft.fft(Gl)[:qmax + 1] / N
        Gex = Gl[0]
        ps = np.cumsum(c)
        print("\nt=%.1f  dd time %.1fs  G_exact(ball)=%.12f%+.12fi" % (t, td, Gex.real, Gex.imag))
        print(" max|c_q - c_q^ref| = %.2e   max|c_q| = %.3e   |G - sum_{q<=qmax}| = %.2e   bound tail (t||K||)^n/n! = %.2e"
              % (abs(c - cref).max(), abs(c).max(), abs(Gex - ps[-1]),
                 sum(np.exp(n_*np.log(t * 6.64) - np.sum(np.log(np.arange(1, n_ + 1)))) for n_ in range(qmax + 1, qmax + 300))))
        print(" |c_q| even orders:", " ".join("%.1e" % abs(x) for x in c[::2]))
