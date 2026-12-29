"""Scattering amplitudes from walks of the target weighted by divided differences of the lead Green function.

phi(H_e) is assembled as a sum over walks of the magnons on the infinite chain.  The divided difference of a walk
depends only on how often each diagonal energy is visited, so walks are grouped into classes labelled by
(start, end, visit counts).  The table of classes consists of integers and is independent of E, U and J.

  python3 walk_classes.py table <depth> <order> <file.pkl>     build the table
  python3 walk_classes.py check <file.pkl>                     amplitudes against the direct solve
  python3 walk_classes.py figure <prefix> <file.pkl> ...       counts, convergence and energy scan; writes csv and pdf
"""
import sys, pickle, time
import numpy as np
from concurrent.futures import ProcessPoolExecutor

def hops(S):
    for i, j in enumerate(S):
        for d in (1, -1):
            if j + d not in S: yield tuple(sorted(S[:i] + (j + d,) + S[i + 1:]))
def npairs(S): return sum(1 for j in S if j + 1 in S)
def dist(a, b): return sum(abs(x - y) for x, y in zip(a, b))

def configs(depth):
    """excited configurations within `depth` moves (hops, or flips of site 0) of the vacuum"""
    seen = {(): 0}; fr = [()]
    for d in range(depth):
        nf = []
        for S in fr:
            flip = tuple(sorted(set(S) ^ {0}))
            for S2 in [flip] + list(hops(S)):
                if S2 not in seen: seen[S2] = d + 1; nf.append(S2)
        fr = nf
    return sorted((S for S in seen if S), key=lambda S: (len(S), S))

def classes_from(args):
    a, targets, order = args
    n = len(a); tset = set(targets); mind = {}
    def md(S):
        if S not in mind: mind[S] = min(dist(S, b) for b in targets)
        return mind[S]
    c0 = [0] * n; c0[npairs(a)] = 1
    layer = {(a, tuple(c0)): 1}; out = {}; nwalks = [0] * (order + 1)
    for q in range(order + 1):
        for (S, c), w in layer.items():
            if S in tset: out.setdefault(S, {})[c] = out.setdefault(S, {}).get(c, 0) + w; nwalks[q] += w
        if q == order: break
        nxt = {}
        for (S, c), w in layer.items():
            for S2 in hops(S):
                if md(S2) > order - q - 1: continue
                p = npairs(S2); c2 = c[:p] + (c[p] + 1,) + c[p + 1:]
                nxt[(S2, c2)] = nxt.get((S2, c2), 0) + w
        layer = nxt
    return a, out, nwalks

def table(depth, order):
    cf = configs(depth); bysec = {}
    for S in cf: bysec.setdefault(len(S), []).append(S)
    jobs = [(a, bysec[len(a)], order) for a in cf]
    with ProcessPoolExecutor() as ex: res = list(ex.map(classes_from, jobs, chunksize=1))
    tab = {a: o for a, o, _ in res}; nw = [sum(col) for col in zip(*[w for _, _, w in res])]      # exact integers
    return dict(depth=depth, order=order, configs=cf, table=tab, nwalks=nw)

def compile_table(T):
    """flatten the table: per class its matrix position, integer weight, order and index of its divided difference"""
    cf = T["configs"]; idx = {S: i for i, S in enumerate(cf)}; dd = {}; r = []; c_ = []; w_ = []; q_ = []; d_ = []
    for a, row in T["table"].items():
        for b, cl in row.items():
            for c, w in cl.items():
                key = (len(a), c)
                if key not in dd: dd[key] = len(dd)
                r.append(idx[b]); c_.append(idx[a]); w_.append(float(w)); q_.append(sum(c) - 1); d_.append(dd[key])
    nmax = max(len(S) for S in cf); C = np.zeros((len(dd), nmax)); sec = np.zeros(len(dd), int)
    for (n, c), i in dd.items(): C[i, :n] = c; sec[i] = n
    return dict(n=len(cf), pos=np.array(r) * len(cf) + np.array(c_), w=np.array(w_), q=np.array(q_), d=np.array(d_), C=C, sec=sec)

def phi_matrix(T, U, J, E, order=None, nk=256):
    """phi(H_e) on the configurations of the table, from the classes, through walks of at most `order` hops"""
    if "flat" not in T: T["flat"] = compile_table(T)
    P = T["flat"]; k = 2 * np.pi * (np.arange(nk) + 0.5) / nk; ek = -2 * np.cos(k); val = np.zeros(len(P["sec"]))
    for n in np.unique(P["sec"]):
        m = P["sec"] == n
        lr = -np.log(8 * n - U * np.arange(n)[:, None] + ek[None, :] - E)            # arguments lie above E + 2
        val[m] = np.exp(P["C"][m, :n] @ lr).mean(axis=1)                              # (-1)^q phi[d_0..d_q] > 0
    use = slice(None) if order is None else P["q"] <= order
    F = np.bincount(P["pos"][use], weights=(P["w"] * J ** P["q"] * val[P["d"]])[use], minlength=P["n"] ** 2)
    nd = len(val) if order is None else len(np.unique(P["d"][use]))
    return F.reshape(P["n"], P["n"]), nd

def contact(cf, g, V):
    idx = {S: i for i, S in enumerate(cf)}; n = len(cf); W = np.zeros((n, n))
    for S, i in idx.items():
        W[i, i] = -(V + 1.5 * g * (0 in S)); f = tuple(sorted(set(S) ^ {0}))
        if f in idx: W[idx[f], i] = -g
    return W, idx[(0,)]

def amplitude(F, W, i0, g, V, E):
    Ninv = np.linalg.solve(np.eye(len(F)) + F @ W, F)
    calW = -V - g * g * Ninv[i0, i0]; v = np.sqrt(4 - E * E)
    return 1j * v / (1j * v - calW)

def direct(cf, U, J, g, V, E):
    """reference: H_e restricted to the same configurations, diagonalized"""
    idx = {S: i for i, S in enumerate(cf)}; n = len(cf); H = np.zeros((n, n))
    for S, i in idx.items():
        H[i, i] = 8 * len(S) - U * npairs(S)
        for S2 in hops(S):
            if S2 in idx: H[idx[S2], i] = -J
    e, Q = np.linalg.eigh(H); F = (Q / np.sqrt((e - E) ** 2 - 4)) @ Q.T
    W, i0 = contact(cf, g, V); return amplitude(F, W, i0, g, V, E)

if __name__ == "__main__":
    if sys.argv[1] == "table":
        t0 = time.time(); T = table(int(sys.argv[2]), int(sys.argv[3])); pickle.dump(T, open(sys.argv[4], "wb"))
        ncl = sum(len(cl) for row in T["table"].values() for cl in row.values())
        print("depth %d order %d: %d configurations, %d walks, %d classes, %.0f s"
              % (T["depth"], T["order"], len(T["configs"]), sum(T["nwalks"]), ncl, time.time() - t0))
        print("walks by order:", [int(x) for x in T["nwalks"]])
    elif sys.argv[1] == "figure":
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        plt.rcParams.update({"font.size": 13})
        pre = sys.argv[2]; Ts = [pickle.load(open(f, "rb")) for f in sys.argv[3:]]; J = 0.75
        g, V, E = 1.6394722115624436, 5.3480533119368605, -0.5596545525425474
        T = Ts[-1]; Q = T["order"]; ncl = np.zeros(Q + 1); dds = [set() for _ in range(Q + 1)]; nwk = [0] * (Q + 1)
        for a, row in T["table"].items():
            for b, cl in row.items():
                for c, w in cl.items(): q = sum(c) - 1; ncl[q] += 1; dds[q].add((len(a), c)); nwk[q] += w
        seen = set(); ndd = []
        for q in range(Q + 1): seen |= dds[q]; ndd.append(len(seen))
        cw, cc = np.cumsum(np.array(nwk, float)), np.cumsum(ncl)
        with open(pre + "_counts.csv", "w") as f:
            f.write("order,walks,classes,distinct_divided_differences\n")
            for q in range(Q + 1): f.write("%d,%d,%d,%d\n" % (q, sum(nwk[:q + 1]), cc[q], ndd[q]))
        print("depth %d, order %d: %d configurations, %.4g walks, %d classes, %d distinct divided differences"
              % (T["depth"], Q, len(T["configs"]), cw[-1], cc[-1], ndd[-1]))
        fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.6))
        ax[0].semilogy(cw, "o-", ms=3, label="walks"); ax[0].semilogy(cc, "s-", ms=3, label="classes")
        ax[0].semilogy(ndd, "^-", ms=3, label="distinct divided differences")
        ax[0].set_xlabel("number of hops"); ax[0].set_ylabel("cumulative number"); ax[0].legend(fontsize=10, frameon=False)
        ax[0].text(0.88, 0.06, "(a)", transform=ax[0].transAxes)
        rows = []
        for T_ in Ts:
            W, i0 = contact(T_["configs"], g, V); qs = list(range(0, T_["order"] + 1, 2))
            for U, ref, ls in ((1.0, 0.0, "-"), (6.5, 1.0, "--")):
                err = [abs(amplitude(phi_matrix(T_, U, J, E, q)[0], W, i0, g, V, E) - ref) for q in qs]
                ax[1].semilogy(qs, err, ls, marker="o", ms=3, label="depth %d, $U=%g$" % (T_["depth"], U))
                rows += [(T_["depth"], U, q, e) for q, e in zip(qs, err)]
                print("depth %d U=%.1f: |t - t_exact| by even order:" % (T_["depth"], U), " ".join("%.1e" % e for e in err))
        ax[1].set_xlabel("number of hops"); ax[1].set_ylabel(r"$|t-t_{\rm exact}|$"); ax[1].legend(fontsize=8, frameon=False, ncol=2, loc="upper right", columnspacing=0.8, handlelength=1.5)
        ax[1].text(0.03, 0.05, "(b)", transform=ax[1].transAxes)
        with open(pre + "_convergence.csv", "w") as f:
            f.write("depth,U,order,error\n"); [f.write("%d,%g,%d,%.6e\n" % r) for r in rows]
        Es = np.linspace(-1.9, 0.0, 191); W, i0     # the depth needed grows towards the threshold for capture with emission of a magnon (near 0.79)
        ref = configs(T["depth"] + 4); dev = 0
        W, i0 = contact(T["configs"], g, V); worst = 0; rows = []
        for U, col in ((1.0, "C0"), (6.5, "C1")):
            tw = np.array([amplitude(phi_matrix(T, U, J, e)[0], W, i0, g, V, e) for e in Es])
            td = np.array([direct(T["configs"], U, J, g, V, e) for e in Es]); worst = max(worst, abs(tw - td).max())
            dev = max(dev, abs(tw - np.array([direct(ref, U, J, g, V, e) for e in Es])).max())
            ax[2].plot(Es, abs(tw) ** 2, col, label="$U=%g$" % U); ax[2].plot(Es[::10], abs(td[::10]) ** 2, ".", color=col, ms=4)
            rows.append(abs(tw) ** 2)
        ax[2].axvline(E, color="gray", lw=0.5); ax[2].set_xlabel("$E$"); ax[2].set_ylabel("$|t|^2$"); ax[2].legend(fontsize=10, frameon=False)
        ax[2].text(0.03, 0.9, "(c)", transform=ax[2].transAxes)
        np.savetxt(pre + "_scan.csv", np.c_[Es, rows[0], rows[1]], delimiter=",", header="E,T_U1,T_U6.5", comments="")
        print("energy scan, %d energies in [-1.9, 0], both chains, one table: max |t_walks - t_direct| = %.2e at equal depth, %.2e against the direct solve at depth %d" % (len(Es), worst, dev, T["depth"] + 4))
        fig.tight_layout(); fig.savefig(pre + ".pdf")
    else:
        T = pickle.load(open(sys.argv[2], "rb")); cf = T["configs"]; J = 0.75
        g, V, E = 1.6394722115624436, 5.3480533119368605, -0.5596545525425474
        W, i0 = contact(cf, g, V)
        for U in (1.0, 6.5):
            print("U = %.1f   direct solve on the same configurations: t = %.12f%+.12fi" % ((U,) + (lambda z: (z.real, z.imag))(direct(cf, U, J, g, V, E))))
            for q in range(2, T["order"] + 1, 2):
                F, nd = phi_matrix(T, U, J, E, q); t = amplitude(F, W, i0, g, V, E)
                print("   order %2d: t = %.12f%+.12fi   |t|^2 = %.3e   distinct divided differences %d" % (q, t.real, t.imag, abs(t) ** 2, nd))
