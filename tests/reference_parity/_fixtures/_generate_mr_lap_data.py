"""Genome-wide summary statistics for ``sp.mr_lap(method='mrlap')`` against R ``MRlap``.

Writes a folder (default ``~/.cache/statspai/mrlap/mr_lap_gw``; it is
about 2 MB and is not committed, since the R generator
``_generate_mr_lap_R.R`` records everything the Python test reads and
the MD5 sums of these files): LD scores in the layout of the LDSC
``eur_w_ld_chr`` folder (``<chr>.l2.ldscore.gz`` with CHR, SNP, BP, CM,
MAF, L2 and ``<chr>.l2.M_5_50``) for 22 chromosomes of 1,200 variants, a
``w_hm3.snplist`` (SNP, A1, A2) and two GWAS (``exposure.tsv.gz``,
``outcome.tsv.gz``: SNP, CHR, POS, A1, A2, Z, N).

The variants, LD scores and alleles are synthetic (not the HapMap3
release), so the fixture can be committed; the LD scores are drawn from
1 + Gamma(1.2, 20), mean 25 as in eur_w_ld_chr, and each chromosome's
``M_5_50`` is 50,000 (each listed variant stands for about 40 reference
variants, so that a realistic GWAS (mean chi-square about 1.6) is
possible on 26,400 variants).  The two GWAS follow the
LD-score model: with ``M`` the sum of the ``M_5_50`` counts, the
exposure's marginal effects are ``sqrt(l_j) b_j`` with ``b_j`` the sum
of an infinitesimal part, ``N(0, 0.7 h2 / M)``, and a sparse part,
zero except for a fraction ``pi`` of the listed variants, where it is
``N(0, 0.3 h2 / (pi M))``; the outcome's are ``alpha`` times those plus an
independent polygenic term; the two samples share ``n_s`` people, so
the sampling errors of the two Z-statistics correlate by
``n_s r / sqrt(n_x n_y)``.

    python tests/reference_parity/_fixtures/_generate_mr_lap_data.py [OUT_DIR]

The bytes are reproducible (gzip with a zero timestamp).
"""

from __future__ import annotations

import gzip
import pathlib
import sys

import numpy as np
import pandas as pd

DEFAULT_OUT = pathlib.Path.home() / ".cache" / "statspai" / "mrlap" / "mr_lap_gw"

N_CHR, PER_CHR = 22, 1200
M_PER_CHR = 50_000  # reference variants each listed variant stands for
N_X, N_Y, N_S = 100_000, 80_000, 40_000  # exposure, outcome, shared
H2_X, PI_X = 0.25, 0.005
SPARSE = 0.3  # share of h2_x carried by the sparse large effects
ALPHA = 0.2  # causal effect, per SD
H2_PLEIO = 0.05
R_OBS = 0.3  # correlation of the two traits' errors in the shared sample


def _write_gz(df: pd.DataFrame, path: pathlib.Path, **kw) -> None:
    """Gzip with a zero timestamp, so the bytes are reproducible."""
    text = df.to_csv(sep="\t", index=False, **kw)
    with open(path, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as fh:
        fh.write(text.encode("utf-8"))


def main(out: pathlib.Path = DEFAULT_OUT) -> None:
    rng = np.random.default_rng(20261222)
    out.mkdir(parents=True, exist_ok=True)
    m_total = N_CHR * M_PER_CHR
    rows = []
    for c in range(1, N_CHR + 1):
        bp = np.sort(rng.choice(np.arange(1, 60_000_000), PER_CHR, replace=False))
        maf = rng.uniform(0.05, 0.5, PER_CHR)
        l2 = 1.0 + rng.gamma(1.2, 20.0, PER_CHR)
        ids = [f"rs{c:02d}{i:05d}" for i in range(PER_CHR)]
        ld = pd.DataFrame(
            {
                "CHR": c,
                "SNP": ids,
                "BP": bp,
                "CM": np.round(bp / 1e6, 6),
                "MAF": np.round(maf, 6),
                "L2": np.round(l2, 4),
            }
        )
        _write_gz(ld, out / f"{c}.l2.ldscore.gz")
        (out / f"{c}.l2.M_5_50").write_text(f"{M_PER_CHR}\n", encoding="utf-8")
        rows.append(ld)
    ld = pd.concat(rows, ignore_index=True)
    alleles = np.array(list("ACGT"))
    a1 = alleles[rng.integers(0, 4, len(ld))]
    a2 = np.array([rng.choice([b for b in "ACGT" if b != x]) for x in a1])
    snps = pd.DataFrame({"SNP": ld.SNP, "A1": a1, "A2": a2})
    snps.to_csv(out / "w_hm3.snplist", sep="\t", index=False)

    l2 = ld.L2.to_numpy()
    causal = rng.random(len(ld)) < PI_X
    sparse = np.where(
        causal,
        rng.normal(0.0, np.sqrt(SPARSE * H2_X / (PI_X * m_total)), len(ld)),
        0.0,
    )
    b = sparse + rng.normal(0.0, np.sqrt((1 - SPARSE) * H2_X / m_total), len(ld))
    bx = np.sqrt(l2) * b
    pleio = np.sqrt(l2) * rng.normal(0.0, np.sqrt(H2_PLEIO / m_total), len(ld))
    by = ALPHA * bx + pleio
    corr = N_S * R_OBS / np.sqrt(N_X * N_Y)
    e = rng.multivariate_normal([0.0, 0.0], [[1.0, corr], [corr, 1.0]], len(ld))
    zx = np.sqrt(N_X) * bx + e[:, 0]
    zy = np.sqrt(N_Y) * by + e[:, 1]
    for name, z, n in (("exposure", zx, N_X), ("outcome", zy, N_Y)):
        gw = pd.DataFrame(
            {
                "SNP": ld.SNP,
                "CHR": ld.CHR,
                "POS": ld.BP,
                "A1": snps.A1,
                "A2": snps.A2,
                "Z": z,
                "N": n,
            }
        )
        _write_gz(gw, out / f"{name}.tsv.gz", float_format="%.17g")


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUT)
