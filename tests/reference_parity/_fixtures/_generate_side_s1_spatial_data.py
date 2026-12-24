"""Polygon vertices of the Columbus data as a Stata ``_shp`` table.

Run once from this directory. Reads ``spatial_survey_columbus.csv`` (WKT) and
writes ``side_s1_columbus_shp.csv`` (``_ID, _X, _Y``; every ring starts with a
missing row, the layout ``spset`` expects), so that ``spmatrix create
contiguity`` sees the same coordinates as ``sp.queen_weights``.
"""

import csv
import re
from pathlib import Path

HERE = Path(__file__).parent

if __name__ == "__main__":
    out = []
    with open(HERE / "spatial_survey_columbus.csv", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            for ring in re.findall(r"\(([^()]+)\)", row["wkt"]):
                out.append((row["POLYID"], "", ""))
                for pt in ring.split(","):
                    x, y = pt.split()
                    out.append((row["POLYID"], x, y))
    with open(
        HERE / "side_s1_columbus_shp.csv", "w", encoding="utf-8", newline=""
    ) as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["_ID", "_X", "_Y"])
        w.writerows(out)
