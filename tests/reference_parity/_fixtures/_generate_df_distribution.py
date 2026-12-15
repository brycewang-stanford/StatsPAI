"""Asymptotic distribution of the Dickey-Fuller t statistic, by inversion.

Writes the knots of ``statspai/panel/_df_distribution.py`` (run from the
repository root; about four minutes on two cores)::

    python tests/reference_parity/_fixtures/_generate_df_distribution.py

The statistic converges to ``N / sqrt(D)`` with ``N = int W* dW`` and
``D = int W*^2 dr``, ``W*`` the Brownian motion itself (no deterministic
term), demeaned (constant) or detrended (constant and trend). Nothing here
is taken from published tables: the joint transform has a closed form and
is inverted numerically.

* ``E exp(a N + b D)``. Let ``z = (W(1), int W, int r W)``. ``N`` and ``D``
  are ``W(1)^2 / 2 - 1 / 2`` and ``int W^2`` plus quadratic forms in ``z``.
  Weighting by ``exp(b int W^2)`` leaves ``W`` Gaussian with covariance
  kernel ``sinh(l s) cosh(l (1 - t)) / (l cosh l)``, ``s <= t``,
  ``l = sqrt(-2 b)``, and has mass ``cosh(l)^(-1/2)``. The transform is then
  ``exp(-a / 2) cosh(l)^(-1/2) det(I - 2 Q S)^(-1/2)`` with ``S`` the
  covariance of ``z`` and ``Q`` the quadratic form.
* ``P(N <= -x sqrt(D))``, ``x >= 0``, is the double contour integral of the
  transform times ``int_0^inf exp(-b d + a x sqrt(d)) dd / (-a)`` over
  ``Re a < 0 < Re b``; the inner integral is an error function. The upper
  tail is the mirror image. The trapezoidal rule on sinh-stretched lines
  converges fast, and two choices of the contour give the same numbers to
  nine digits (printed below), which is the accuracy check.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.special import ndtri, wofz

G_INV = np.linalg.inv(np.array([[1.0, 0.5], [0.5, 1.0 / 3.0]]))


def determinant(a, b, trend):
    """``cosh(l) det(I - 2QS)`` without its factor ``exp(l)``, and ``l``."""
    lam = np.sqrt(-2.0 * b + 0j)
    lam = np.where(lam.real < 0, -lam, lam)
    e = np.exp(-lam)
    cosh, tanh = (1 + e * e) / 2, (1 - e * e) / (1 + e * e)
    sech = e / cosh
    s11 = tanh / lam
    if trend == "n":
        return (1 - a * s11) * cosh, lam
    s12 = (1 - sech) / lam**2
    s22 = (1 - tanh / lam) / lam**2
    if trend == "c":
        Q = [[a / 2, -a / 2], [-a / 2, -b]]
        S = [[s11, s12], [s12, s22]]
    else:
        s13 = 1 / lam**2 - tanh / lam**3
        s23 = 1 / (2 * lam**2) - (1 - sech) / lam**4
        s33 = 1 / (3 * lam**2) - 1 / lam**4 + tanh / lam**5
        S = [[s11, s12, s13], [s12, s22, s23], [s13, s23, s33]]
        g = G_INV  # N = (W1^2 - 1)/2 - h'g(W1, W1 - h1), D = int W^2 - h'g h
        q12, q13 = -a * (g[0, 0] + g[0, 1]) / 2, -a * (g[1, 0] + g[1, 1]) / 2
        q22 = a * g[0, 1] - b * g[0, 0]
        q23 = a * g[1, 1] / 2 - b * g[0, 1]
        Q = [[a / 2, q12, q13], [q12, q22, q23], [q13, q23, -b * g[1, 1]]]
    k = len(Q)
    M = np.empty(np.broadcast(a, b).shape + (k, k), complex)
    for i in range(k):
        for j in range(k):
            M[..., i, j] = (i == j) - 2 * sum(Q[i][m] * S[m][j] for m in range(k))
    return np.linalg.det(M) * cosh, lam


def tail(trend, upper, xs, tau, gamma, nu=1000, ns=1300, ru=3000.0, rs=20000.0):
    """``P(N <= -x sqrt D)``, or ``P(N > x sqrt D)`` with ``upper``."""
    sign = 1.0 if upper else -1.0
    cu, cs = max(gamma, 0.5) * 1.5, max(tau, 0.4) * 1.5
    hu = np.linspace(-np.arcsinh(ru / cu), np.arcsinh(ru / cu), 2 * nu + 1)
    hs = np.linspace(0.0, np.arcsinh(rs / cs), ns + 1)
    b = gamma + 1j * cu * np.sinh(hu)
    a = sign * tau + 1j * cs * np.sinh(hs)
    wu = cu * np.cosh(hu) * (hu[1] - hu[0])
    ws = cs * np.cosh(hs) * (hs[1] - hs[0])
    ws[0] /= 2

    def phase(d, lam):
        return np.angle(d * np.exp(1j * lam.imag))

    # the square root is followed continuously from the real point
    first = phase(*determinant(a[:1][None, :], b[:, None], trend))[:, 0]
    up = np.unwrap(first[nu:])
    down = np.unwrap(first[: nu + 1][::-1])[::-1]
    first = np.concatenate([down[:-1], up])
    out = np.zeros(len(xs))
    for lo in range(0, 2 * nu + 1, 60):
        r = slice(lo, lo + 60)
        A, B = a[None, :], b[r][:, None]
        d, lam = determinant(A, B, trend)
        ang = np.unwrap(phase(d, lam), axis=1)
        ang += (first[r] - ang[:, 0])[:, None]
        W = np.exp(-A / 2 - 0.5 * (np.log(np.abs(d)) + lam.real) - 0.5j * ang)
        W = W * wu[r][:, None] * ws[None, :] / (sign * A)
        for i, x in enumerate(xs):
            z = sign * A * abs(x) / (2 * np.sqrt(B))
            inner = (1 - np.sqrt(np.pi) * z * wofz(1j * z)) / B
            out[i] += (W * inner).sum().real / (2 * np.pi**2)
    return out


CONTOURS = {
    "n": (((2, 2), (0.5, 1)), ((0.4, 0.3), (0.6, 0.2)), (-7.0, 3.5)),
    "c": (((1.5, 2), (2, 1.5)), ((2, 1.5), (1, 2)), (-7.0, 3.5)),
    "ct": (((2, 4), (3, 3)), ((4, 3), (2, 4)), (-7.0, 2.5)),
}
NEAR = dict(nu=600, ns=4000, ru=1500.0, rs=60000.0)  # slow decay near zero


def knots(trend):
    lower, upper, (lo, hi) = CONTOURS[trend]
    x = np.round(np.arange(lo, hi + 0.01, 0.1), 2)
    x = x[x != 0.0]
    z = np.zeros(len(x))
    for up, path in ((False, lower), (True, upper)):
        for near in (False, True):
            m = ((x > 0) == up) & ((np.abs(x) < 0.35) == near)
            opts = NEAR if near else {}
            p = tail(trend, up, x[m], *path[0], **opts)
            check = tail(trend, up, x[m], *path[1], **opts)
            print(trend, up, near, "two contours differ by", np.abs(p - check).max())
            z[m] = -ndtri(p) if up else ndtri(p)
    if trend == "n":  # P(N <= 0) = P(W(1)^2 <= 1); the density has a kink there
        at = np.searchsorted(x, 0.0)
        x, z = np.insert(x, at, 0.0), np.insert(z, at, ndtri(0.6826894921370859))
    return x, z


def main() -> None:
    root = Path(__file__).resolve().parents[3]
    target = root / "src/statspai/panel/_df_distribution.py"
    text = target.read_text(encoding="utf-8")
    head, _, rest = text.partition("# <knots>\n")
    _, _, foot = rest.partition("# </knots>\n")
    lines = ["_KNOTS: Dict[str, Tuple[Tuple[float, ...], Tuple[float, ...]]] = {\n"]
    for trend in CONTOURS:
        x, z = knots(trend)
        lines.append(f'    "{trend}": (\n        (\n')
        for block in (x, z):
            if block is z:
                lines.append("        ),\n        (\n")
            fmt = "{:.1f}" if block is x else "{:.7f}"
            width = 8 if block is x else 6
            cells = [fmt.format(v) for v in block]
            for i in range(0, len(cells), width):
                lines.append("            " + ", ".join(cells[i : i + width]) + ",\n")
        lines.append("        ),\n    ),\n")
    lines.append("}\n")
    body = "# <knots>\n" + "".join(lines) + "# </knots>\n"
    target.write_text(head + body + foot, encoding="utf-8")


if __name__ == "__main__":
    main()
