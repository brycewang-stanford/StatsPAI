"""Write the two fetched panels ``did_paper_gallery_double.do`` reads.

    python tests/external_parity/did_paper_gallery_prepare.py WORKDIR
    stata-mp -b do tests/external_parity/did_paper_gallery_double.do WORKDIR

The panels are not redistributed (no licence at the source); the do-file's
output, ``data/did_paper_gallery_double_Stata.csv``, is.
"""

import pathlib
import sys

import statspai as sp

out = pathlib.Path(sys.argv[1])
sp.datasets.lalonde_panel().to_csv(out / "lalonde.csv", index=False)
jel = sp.datasets.jel_medicaid(sample="2x2")
jel[jel["year"].isin([2013, 2014])].to_csv(out / "jel.csv", index=False)
