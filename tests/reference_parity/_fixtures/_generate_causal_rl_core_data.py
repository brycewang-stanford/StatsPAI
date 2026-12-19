"""Data for ``test_causal_rl_core_parity.py``.

Three small tables, each read as the same bytes by StatsPAI and by
``_generate_causal_rl_core_R.R``:

* ``causal_rl_core_mdp.csv``: logged transitions ``(s, a, r, s_next)`` of a
  4-state, 3-action Markov decision process with noisy rewards and random
  transitions. Every (state, action) cell is visited, so the empirical MDP
  is complete.
* ``causal_rl_core_cpo.csv``: one-step trajectories ``(s, a, r)`` with a
  continuous action and a linear reward.
* ``causal_rl_core_smdp.csv``: 25 trajectories of 12 steps of a
  two-dimensional linear system with one action, with explicit next-state
  columns ``ns1, ns2`` and with ``traj, t`` so that the next state can also
  be derived by shifting within the trajectory.

Run from the repository root::

    python tests/reference_parity/_fixtures/_generate_causal_rl_core_data.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def main() -> None:
    rng = np.random.default_rng(20261220)

    # ---- tabular MDP ------------------------------------------------------
    n, n_s, n_a = 600, 4, 3
    s = rng.integers(0, n_s, size=n)
    a = rng.integers(0, n_a, size=n)
    # make sure every cell is visited at least twice
    grid = np.array([(i, j) for i in range(n_s) for j in range(n_a)] * 2)
    s[: len(grid)], a[: len(grid)] = grid[:, 0], grid[:, 1]
    base = np.array(
        [[0.2, 1.0, -0.5], [0.8, -0.3, 0.4], [-1.0, 0.1, 0.9], [0.5, 0.6, -0.2]]
    )
    r = base[s, a] + rng.normal(scale=0.5, size=n)
    # transitions: mostly (s + a) mod 4, sometimes anywhere
    s_next = np.where(
        rng.uniform(size=n) < 0.7, (s + a) % n_s, rng.integers(0, n_s, size=n)
    )
    pd.DataFrame({"s": s, "a": a, "r": r, "s_next": s_next}).to_csv(
        HERE / "causal_rl_core_mdp.csv", index=False, float_format="%.17g"
    )

    # ---- one-step linear SCM ---------------------------------------------
    n = 300
    s = rng.normal(size=n)
    a = 0.4 * s + rng.normal(size=n)
    r = 1.0 + 0.7 * s - 1.3 * a + rng.normal(scale=0.8, size=n)
    pd.DataFrame({"s": s, "a": a, "r": r}).to_csv(
        HERE / "causal_rl_core_cpo.csv", index=False, float_format="%.17g"
    )

    # ---- linear system ----------------------------------------------------
    A = np.array([[0.8, 0.1], [-0.2, 0.6]])
    B = np.array([0.5, -0.3])
    rows = []
    for traj in range(25):
        state = rng.normal(size=2)
        for t in range(12):
            act = -0.3 * state[0] + rng.normal()
            rew = 1.0 * state[0] - 0.5 * state[1] + 0.2 * act + rng.normal(scale=0.3)
            nxt = A @ state + B * act + rng.normal(scale=0.2, size=2)
            rows.append((traj, t, state[0], state[1], act, rew, nxt[0], nxt[1]))
            state = nxt
    smdp = pd.DataFrame(rows, columns=["traj", "t", "s1", "s2", "a", "r", "ns1", "ns2"])
    # shuffle the rows: the derived-next-state path has to sort them itself
    smdp = smdp.iloc[rng.permutation(len(smdp))].reset_index(drop=True)
    smdp.to_csv(HERE / "causal_rl_core_smdp.csv", index=False, float_format="%.17g")


if __name__ == "__main__":
    main()
