"""StatsPAI LP-DiD parity, non-absorbing treatment (Python side) -- Module 92.

Runs ``sp.lp_did`` on a panel whose treatment switches off and, for some
units, on again. Two specifications:

  * ``stab``  : ``nonabsorbing=3``. Every entry into treatment is an event
    when the unit's status was stable for three periods before it and stays
    on through the horizon; a control has had a stable status, 0 or 1, over
    the same window (Stata ``lpdid, nonabsorbing(3)``).
  * ``first`` : ``first_treatment=True``. Each unit's first entry, against
    units not yet treated through the horizon
    (Stata ``lpdid, nonabsorbing(, notyet firsttreat)``).

The Stata side (``tests/stata_parity/92_lpdid_nonabsorbing.do``) is the
reference that matters: ``lpdid`` is the authors' own companion package to
Dube, Girardi, Jorda and Taylor (2025). The R side transcribes the sample
rules directly, because no LP-DiD package is installed there.

The panel is balanced. On a panel with gaps ``sp.lp_did`` counts a switch
hidden in a gap and ``lpdid`` does not, a documented departure
(``docs/dev/modules/did.md``) that a parity module must not sit on.

Tolerance: rel < 1e-10. All three sides solve the same OLS on the same rows.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statspai as sp

from _common import PARITY_SEED, ParityRecord, dump_csv, write_results

MODULE = "92_lpdid_nonabsorbing"
HORIZONS = (-3, 4)
# h = -1 is the base period: identically zero, so it is not compared.
COMPARED_HORIZONS = (-3, -2, 0, 1, 2, 3, 4)
STABILIZATION = 3
SPECS = {
    "stab": dict(nonabsorbing=STABILIZATION),
    "first": dict(first_treatment=True),
}


def make_data(
    n_units: int = 240, n_periods: int = 16, seed: int = PARITY_SEED
) -> pd.DataFrame:
    """A quarter never treated, a quarter enters and stays, half enter, leave
    and may return. Effect 1.5 while treated, 0.6 of it the period after exit."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_units):
        kind = i % 4
        on = np.zeros(n_periods + 1, dtype=int)
        if kind == 1:
            on[int(rng.integers(4, 12)) :] = 1
        elif kind in (2, 3):
            start = int(rng.integers(3, 8))
            stop = start + int(rng.integers(2, 5))
            on[start:stop] = 1
            if kind == 3:
                on[stop + int(rng.integers(2, 5)) :] = 1
        unit_fe = rng.normal(0.0, 1.0)
        for t in range(1, n_periods + 1):
            d = int(on[t])
            carry = 0.6 * 1.5 if (not d and on[t - 1]) else 0.0
            rows.append(
                {
                    "unit": i,
                    "time": t,
                    "d": d,
                    "y": unit_fe + 0.3 * t + 1.5 * d + carry + rng.normal(0.0, 0.5),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    df = make_data()
    dump_csv(df, MODULE)

    rows: list[ParityRecord] = []
    for name, kwargs in SPECS.items():
        fit = sp.lp_did(
            df,
            y="y",
            unit="unit",
            time="time",
            treatment="d",
            horizons=HORIZONS,
            **kwargs,
        )
        es = pd.DataFrame(fit.model_info["event_study"]).set_index("relative_time")
        for h in COMPARED_HORIZONS:
            rows.append(
                ParityRecord(
                    module=MODULE,
                    side="py",
                    statistic=f"{name}_h{h}_att",
                    estimate=float(es.loc[h, "att"]),
                    se=float(es.loc[h, "se"]),
                    n=int(es.loc[h, "n_obs"]),
                )
            )
        for window in ("pre", "post"):
            pooled = fit.model_info["pooled"][window]
            rows.append(
                ParityRecord(
                    module=MODULE,
                    side="py",
                    statistic=f"{name}_pooled_{window}",
                    estimate=float(pooled["estimate"]),
                    se=float(pooled["se"]),
                    n=int(pooled["n_obs"]),
                )
            )

    write_results(
        MODULE,
        "py",
        rows,
        extra={
            "stabilization": STABILIZATION,
            "time_fe": True,
            "cluster": "unit",
            "horizons": list(HORIZONS),
            "reference_kind": "stata_lpdid_and_direct_r_transcription",
        },
    )


if __name__ == "__main__":
    main()
