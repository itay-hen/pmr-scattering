"""Scattering with the projectile integrated out exactly.  Shares no code with uPMR.

On the excited sector of the target alone,
    N = sqrt((H_T - E)^2 - 4) - (V + g X_0 + 3/2 g n_0),
    W(E) = -V - g^2 [N^{-1}]_{00},   t = i v / (i v - W),
where 0 labels the configuration with one magnon on the contact site.

usage: python3 target_space.py small L        dense check on a ring of L sites
       python3 target_space.py chain [csv]    48-site ring, truncated by graph distance
"""
import sys, time, numpy as np

def amp(W, E):
    v = np.sqrt(4 - E * E); return 1j * v / (1j * v - W)

def fS(e, E):
    return np.sqrt((e - E) ** 2 - 4)

def small(L):
    n = 1 << L
    occ = np.array([[(s >> j) & 1 for j in range(L)] for s in range(n)])
    m = occ.sum(1); bonds = sum(occ[:, j] * occ[:, (j + 1) % L] for j in range(L))
    hop = np.zeros((n, n))
    for s in range(n):
        for j in range(L):
            k = (j + 1) % L
            if occ[s, j] != occ[s, k]: hop[s ^ (1 << j) ^ (1 << k), s] += 1
    X0 = np.zeros((n, n))
    for s in range(n): X0[s ^ 1, s] = 1
    n0 = occ[:, 0].astype(float)
    worst = 0
    for U in (1.0, 6.5):
        for (g, V, J, E) in [(1.6394722115624436, 5.3480533119368605, .75, -0.5596545525425474),
                             (1.6394722115624436, 5.3480533119368605, .75, -0.3),
                             (1.2, 3.1, .5, .7)]:
            H = np.diag(8.0 * m - U * bonds) - J * hop
            # reference: full problem, leads eliminated channel by channel
            e, S = np.linalg.eigh(H)
            G = np.empty(n, complex); G[0] = -1j / np.sqrt(4 - E * E); G[1:] = -1 / fS(e[1:], E)
            Wt = -(V * np.eye(n) + g * (S.T @ X0 @ S) + 1.5 * g * (S.T * n0) @ S)
            rhs = np.zeros(n, complex); rhs[0] = 1
            tref = np.linalg.solve(np.eye(n) - G[:, None] * Wt, rhs)[0]
            # target-space operator on the excited sector
            He = H[1:, 1:]; ee, Se = np.linalg.eigh(He)
            Nop = (Se * fS(ee, E)) @ Se.T - (V * np.eye(n - 1) + g * X0[1:, 1:] + 1.5 * g * np.diag(n0[1:]))
            x = np.linalg.solve(Nop, np.eye(n - 1)[:, 0])     # state 1 = magnon on site 0
            t = amp(-V - g * g * x[0], E)
            worst = max(worst, abs(t - tref))
            print(f"L={L} U={U} E={E:+.4f} t={t:.12f} |diff|={abs(t-tref):.2e}", flush=True)
    print("largest difference", worst)

def ball(L, depth):
    start = (0,); seen = {start: 0}; frontier = [start]
    for d in range(depth):
        new = []
        for c in frontier:
            s = set(c); nb = []
            for j in c:
                for k in ((j + 1) % L, (j - 1) % L):
                    if k not in s: nb.append(tuple(sorted(s - {j} | {k})))
            f = tuple(sorted(s ^ {0}))
            if f: nb.append(f)
            for z in nb:
                if z not in seen: seen[z] = d + 1; new.append(z)
        frontier = new
    return list(seen)

def chain(U, g, V, J, E, depth, L=48):
    conf = ball(L, depth); idx = {c: i for i, c in enumerate(conf)}; n = len(conf)
    Sop = np.zeros((n, n)); Wop = np.zeros((n, n))
    by_m = {}
    for c in conf: by_m.setdefault(len(c), []).append(idx[c])
    for mm, ids in by_m.items():
        loc = {i: a for a, i in enumerate(ids)}; H = np.zeros((len(ids), len(ids)))
        for i in ids:
            c = conf[i]; s = set(c)
            H[loc[i], loc[i]] = 8 * mm - U * sum(((j + 1) % L) in s for j in c)
            for j in c:
                for k in ((j + 1) % L, (j - 1) % L):
                    if k not in s:
                        z = idx.get(tuple(sorted(s - {j} | {k})))
                        if z is not None: H[loc[z], loc[i]] = -J
        e, S = np.linalg.eigh(H)
        Sop[np.ix_(ids, ids)] = (S * fS(e, E)) @ S.T
    for i, c in enumerate(conf):
        Wop[i, i] = V + 1.5 * g * (0 in c)
        z = idx.get(tuple(sorted(set(c) ^ {0})))
        if z is not None: Wop[z, i] = g
    x = np.linalg.solve(Sop - Wop, np.eye(n)[:, 0])
    return amp(-V - g * g * x[0], E), n

if __name__ == "__main__" and sys.argv[1] == "small":
    small(int(sys.argv[2]))
elif __name__ == "__main__":
    g, V, J = 1.6394722115624436, 5.3480533119368605, .75
    out = open(sys.argv[2], "w") if len(sys.argv) > 2 else None
    if out: out.write("U,E,depth,configs,t_re,t_im,seconds\n")
    for U, E in [(6.5, -0.3), (6.5, -0.5596545525425474), (1.0, -0.5596545525425474)]:
        for d in range(2, 19):
            t0 = time.time(); t, n = chain(U, g, V, J, E, d); dt = time.time() - t0
            print(f"U={U} E={E:+.5f} depth={d} configs={n} t={t.real:+.13f}{t.imag:+.13f}i  {dt:.2f}s", flush=True)
            if out: out.write(f"{U},{E},{d},{n},{t.real!r},{t.imag!r},{dt}\n"); out.flush()
