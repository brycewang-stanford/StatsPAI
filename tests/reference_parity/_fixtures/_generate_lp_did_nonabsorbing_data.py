"""Panels for ``sp.lp_did`` with a treatment that switches off and on again.

Built for ``nonabsorbing=`` and ``first_treatment=`` against Stata ``lpdid``
1.0.2 (``_generate_lp_did_nonabsorbing_Stata.do``).

The design gives every sample rule something to decide: a fifth of the units
are never treated, some enter and stay, some enter and leave, some return
after a long gap and some after a gap shorter than the stabilization window
(so a re-entry is not a clean event and the unit is not a clean control in
between). The effect builds up over three periods and fades over two after an
exit, so an unclean control moves the estimate. ``st`` groups six units, for
``cluster=``.

The second panel is the first with rows removed: about six percent at random,
a late start for some units and an early end for others. It pins how gaps are
handled (a missing row is an unknown treatment and a missing outcome). In it
some units change status inside a gap, which ``lpdid`` does not see; the
third panel drops those units, so that the two implementations must agree on
it exactly.

    python tests/reference_parity/_fixtures/_generate_lp_did_nonabsorbing_data.py
"""

from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
BALANCED = "lp_did_nonabsorbing_panel"
UNBALANCED = "lp_did_nonabsorbing_unbalanced"
GAPS_CLEAN = "lp_did_nonabsorbing_gaps_clean"


def build() -> pd.DataFrame:
    rng = np.random.default_rng(20261218)
    n_units, T = 240, 30
    rows = []
    for i in range(1, n_units + 1):
        kind = rng.choice(
            ["never", "stay", "leave", "return", "quick_return"],
            p=[0.20, 0.25, 0.20, 0.25, 0.10],
        )
        d = np.zeros(T + 1, dtype=int)  # 1-based periods
        if kind != "never":
            enter = int(rng.integers(6, 15))
            if kind == "stay":
                d[enter:] = 1
            else:
                leave = enter + int(rng.integers(4, 10))
                d[enter:leave] = 1
                if kind in ("return", "quick_return"):
                    gap = (
                        int(rng.integers(5, 9))
                        if kind == "return"
                        else int(rng.integers(1, 4))
                    )
                    d[min(leave + gap, T + 1) :] = 1
        alpha = float(rng.normal())
        slope = float(rng.normal(0.0, 0.05))
        exposure, effect = 0, 0.0
        for t in range(1, T + 1):
            if d[t] == 1:
                exposure += 1
                effect = 2.0 * min(exposure, 3) / 3.0
            else:
                exposure = 0
                effect = max(effect - 1.0, 0.0)  # fades over two periods
            y = alpha + (0.2 + slope) * t + effect + float(rng.normal(0.0, 0.6))
            rows.append(
                {"unit": i, "time": t, "st": (i - 1) // 6 + 1, "d": int(d[t]), "y": y}
            )
    return pd.DataFrame(rows)


def unbalance(df: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(20261219)
    keep = rng.random(len(df)) > 0.06
    start = pd.Series(1, index=range(1, 241))
    end = pd.Series(30, index=range(1, 241))
    late = rng.choice(np.arange(1, 241), size=30, replace=False)
    start.loc[late[:15]] = rng.integers(3, 8, size=15)
    end.loc[late[15:]] = rng.integers(22, 29, size=15)
    inside = (df["time"] >= df["unit"].map(start)) & (df["time"] <= df["unit"].map(end))
    return df[keep & inside.to_numpy()].reset_index(drop=True)


def hidden_change_units(df: pd.DataFrame) -> set:
    """Units whose treatment differs across a run of missing periods."""
    out = set()
    for u, g in df.sort_values(["unit", "time"]).groupby("unit"):
        t, d = g["time"].to_numpy(), g["d"].to_numpy()
        gap = np.diff(t) > 1
        if np.any(gap & (np.diff(d) != 0)):
            out.add(u)
    return out


def main() -> None:
    df = build()
    df.to_csv(HERE / f"{BALANCED}.csv", index=False, float_format="%.17g")
    # Fit what the reference reads: the parsed values, not the generator's.
    back = pd.read_csv(HERE / f"{BALANCED}.csv")
    unb = unbalance(back)
    unb.to_csv(HERE / f"{UNBALANCED}.csv", index=False, float_format="%.17g")
    clean = unb[~unb["unit"].isin(hidden_change_units(unb))]
    clean.to_csv(HERE / f"{GAPS_CLEAN}.csv", index=False, float_format="%.17g")


if __name__ == "__main__":
    main()
