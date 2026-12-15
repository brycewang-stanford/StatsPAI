"""StatsPAI original-data parity (Python side) -- Module 04.

Runs sp.regress (naive + adjusted) and sp.psm on the *original*
MatchIt::lalonde NSW+PSID-1 sample (Dehejia-Wahba 1999).
"""

from __future__ import annotations

import statspai as sp

from _common import OrigRecord, read_csv, write_results

MODULE = "04_lalonde_original"


def main() -> None:
    df = read_csv(MODULE)
    n = len(df)

    naive = sp.regress("re78 ~ treat", data=df, robust="hc1")
    adj = sp.regress(
        "re78 ~ treat + age + educ + black + hispanic + married + nodegree + re74 + re75",
        data=df,
        robust="hc1",
    )
    X = ["age", "educ", "black", "hispanic", "married", "nodegree", "re74", "re75"]
    # MatchIt::matchit(method = "nearest", replace = TRUE) breaks ties by
    # its own search; ties="matchit" runs that search (sp.match's default
    # ties="all" averages over equally close controls, as teffects does).
    psm = sp.psm(df, y="re78", d="treat", X=X, method="nn", ties="matchit")
    # The same matching on MatchIt's own scores: separates the matching
    # rule from the score estimate (see the R script).
    df_ps = df.assign(
        matchit_ps=read_csv("04_lalonde_matchit_distance")["matchit_ps"].to_numpy(
            dtype=float
        )
    )
    psm_given = sp.psm(
        df_ps,
        y="re78",
        d="treat",
        X=X,
        method="nn",
        ties="matchit",
        pscore="matchit_ps",
    )

    rows = [
        OrigRecord(
            module=MODULE,
            side="py",
            statistic="naive_ols_att",
            estimate=float(naive.params["treat"]),
            se=float(naive.std_errors["treat"]),
            n=n,
            published=-8498,
            citation="Dehejia-Wahba (1999) Table 3, naive OLS",
        ),
        OrigRecord(
            module=MODULE,
            side="py",
            statistic="adj_ols_att",
            estimate=float(adj.params["treat"]),
            se=float(adj.std_errors["treat"]),
            n=n,
            published=218,
            citation="Dehejia-Wahba (1999) Table 3, covariate-adjusted OLS",
        ),
        OrigRecord(
            module=MODULE,
            side="py",
            statistic="psm_att",
            estimate=float(psm.estimate),
            se=float(psm.se) if psm.se is not None else None,
            n=n,
            published=1794,
            citation="Dehejia-Wahba (1999) Table 4, PSM 1:1 NN",
            extra={
                "ties": "matchit",
                "note": (
                    "Same search as MatchIt. One treated unit (row 131) "
                    "differs: its two nearest controls (rows 560 and 593) "
                    "have identical covariates, and R's glm gives them "
                    "scores one ulp apart, so MatchIt takes the strictly "
                    "closer one; StatsPAI's scores for the two are equal "
                    "and the tie rule takes the other. psm_att_matchit_score "
                    "runs the same matching on MatchIt's scores."
                ),
            },
        ),
        OrigRecord(
            module=MODULE,
            side="py",
            statistic="psm_att_matchit_score",
            estimate=float(psm_given.estimate),
            se=float(psm_given.se) if psm_given.se is not None else None,
            n=n,
            published=1794,
            citation=("Dehejia-Wahba (1999) Table 4, PSM 1:1 NN (MatchIt's scores)"),
            extra={"ties": "matchit", "pscore": "MatchIt distance, %.17g"},
        ),
    ]

    write_results(
        MODULE, "py", rows, extra={"data_source": "MatchIt::lalonde", "n_obs": n}
    )


if __name__ == "__main__":
    main()
