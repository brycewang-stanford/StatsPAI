"""Random counterfactual queries for the comparison with R ``cfid``.

Writes ``counterfactual_id_queries.json``: 1,200 queries on random graphs
of three or four binary variables (each ordered pair joined by an arc with
probability 1/2 and by a bidirected edge with probability 1/4). A query is
one or two counterfactual events and zero to two conditioning events; an
event is ``[variable, value, {intervened: value}]``. Same generator as the
enumeration check in ``tests/test_counterfactual_identification.py``,
another seed.

    python tests/reference_parity/_fixtures/_generate_counterfactual_id_queries.py
"""

import itertools
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
N_QUERIES = 1200


def _graph(rng):
    k = int(rng.integers(3, 5))
    V = [f"V{i}" for i in range(k)]
    pairs = list(itertools.combinations(V, 2))
    directed = [list(p) for p in pairs if rng.random() < 0.5]
    bidirected = [list(p) for p in pairs if rng.random() < 0.25]
    return V, directed, bidirected


def _event(rng, V):
    v = V[int(rng.integers(len(V)))]
    do = {x: int(rng.integers(2)) for x in V if x != v and rng.random() < 0.35}
    return [v, int(rng.integers(2)), do]


def main() -> None:
    rng = np.random.default_rng(20261220)
    out = []
    for q in range(N_QUERIES):
        V, directed, bidirected = _graph(rng)
        event = [_event(rng, V) for _ in range(int(rng.integers(1, 3)))]
        given = [_event(rng, V) for _ in range(int(rng.integers(0, 3)))]
        out.append(
            {
                "id": q,
                "nodes": V,
                "directed": directed,
                "bidirected": bidirected,
                "event": event,
                "given": given,
            }
        )
    (HERE / "counterfactual_id_queries.json").write_text(
        json.dumps(out), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
