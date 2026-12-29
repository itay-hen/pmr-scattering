"""Lower bound mu on M = H - E over all states with at least one magnon, for a contact on m sites of the square lattice
(J <= 1, U <= 2J), verified with interval arithmetic.
H >= h_lead + a N + P_0 A with a = 8 - 4J, A = -V - sum_j (g X_j + c g n_j); eliminating the lead leaves
T(eps) = sqrt((a(k + n_out) - eps)^2 - 4) + A on the symmetric states of the m contact sites, tridiagonal in k.
M >= mu if T(E + mu) > 0 for (n_out, k >= 1) = (0, .) and for (n_out, k >= 0) = (1, .).
usage: python3 many_site_gap.py m g mu [V E J U c]"""
import sys
from mpmath import iv, mpf
iv.dps = 30
def positive(m, g, V, eps, a, c, nout, k0):
    piv = None
    for k in range(k0, m + 1):
        x = a * (k + nout) - eps
        if not (x > 2): return False
        d = iv.sqrt(x * x - 4) - V - c * g * k
        if piv is not None: d = d - g * g * k * (m - k + 1) / piv      # <k|sum X|k-1>^2 = k (m - k + 1)
        if not (d > 0): return False
        piv = d
    return True
if __name__ == "__main__":
    q = lambda s: iv.mpf(s)
    m = int(sys.argv[1]); g, mu = q(sys.argv[2]), q(sys.argv[3]); r = sys.argv[4:] + [None] * 5
    V = q(r[0] or "0.5"); E = q(r[1] or "0"); J = q(r[2] or "0.75"); U = q(r[3] or "1"); c = q(r[4] or "1.5")
    assert U <= 2 * J and J <= 1
    a = 8 - 4 * J; ok = positive(m, g, V, E + mu, a, c, 0, 1) and positive(m, g, V, E + mu, a, c, 1, 0)
    print(f"m={m} g={sys.argv[2]} mu={sys.argv[3]}: M >= mu", "VERIFIED" if ok else "NOT verified")
