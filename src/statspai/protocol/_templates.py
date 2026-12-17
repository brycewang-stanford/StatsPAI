"""Starting protocols for the common designs.

A template is a first draft for a person to edit. It adds no estimator
and no threshold of its own: each step is a call to a public function,
and every gate says where its threshold comes from.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from ._spec import FORMAT, _error

DESIGNS = ("did", "iv", "rd", "regression")

_LEVEL = "conventional 5% level"


def _names(value: Any) -> List[str]:
    if value is None:
        return []
    return [value] if isinstance(value, str) else [str(v) for v in value]


def _need(design: str, **given: Any) -> None:
    missing = [k for k, v in given.items() if v is None or v == []]
    if missing:
        raise _error(
            f"design {design!r} needs {', '.join(missing)}.",
            f"sp.analysis_protocol({design!r}, "
            + ", ".join(f"{k}=..." for k in given)
            + ")",
            missing=missing,
        )


def _clean(args: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in args.items() if v is not None and v != []}


def _did(c: Dict[str, Any]) -> List[Dict[str, Any]]:
    _need("did", y=c["y"], id=c["id"], time=c["time"], cohort=c["cohort"])
    covariates = _names(c["covariates"])
    cluster = c["cluster"] or c["id"]
    control = c["control_group"] or "nevertreated"
    other = "notyettreated" if control == "nevertreated" else "nevertreated"
    group_time = {"y": c["y"], "g": c["cohort"], "t": c["time"], "i": c["id"]}
    return [
        {
            "id": "main",
            "role": "primary",
            "call": "did_workflow",
            "args": _clean(
                {
                    "y": c["y"],
                    "id": c["id"],
                    "time": c["time"],
                    "cohort": c["cohort"],
                    "covariates": covariates,
                    "cluster": cluster,
                    "target": "overall",
                    "control_group": control,
                    "skip": ["robustness"],
                }
            ),
            "gate": [
                {
                    "metric": "steps.design.status",
                    "op": "!=",
                    "value": "fail",
                    "on_fail": "stop",
                    "because": "a design that cannot identify the target has no "
                    "estimate to report (Roth et al. 2023)",
                },
                {
                    "metric": "steps.pretrends.status",
                    "op": "not_in",
                    "value": ["fail", "caution"],
                    "on_fail": "caution",
                    "because": "pre-trend test and the trend it could have missed "
                    "(Roth 2022)",
                },
                {
                    "metric": "steps.sensitivity.status",
                    "op": "not_in",
                    "value": ["fail", "caution"],
                    "on_fail": "caution",
                    "because": "sign survives a violation as large as the largest "
                    "pre-treatment one (Rambachan and Roth 2023)",
                },
            ],
        },
        {
            "id": "other_comparison_group",
            "role": "variation",
            "call": "callaway_santanna",
            "args": _clean(
                {
                    **group_time,
                    "x": covariates,
                    "control_group": other,
                    "clustervars": cluster,
                }
            ),
        },
        {
            "id": "sun_abraham",
            "role": "variation",
            "call": "sun_abraham",
            "args": _clean(
                {**group_time, "covariates": covariates, "cluster": cluster}
            ),
        },
        {
            "id": "imputation",
            "role": "variation",
            "call": "did_imputation",
            "args": _clean(
                {
                    "y": c["y"],
                    "group": c["id"],
                    "time": c["time"],
                    "first_treat": c["cohort"],
                    "controls": covariates,
                    "cluster": cluster,
                }
            ),
        },
    ]


def _iv(c: Dict[str, Any]) -> List[Dict[str, Any]]:
    instruments = _names(c["instruments"])
    _need("iv", y=c["y"], treat=c["treat"], instruments=instruments)
    exog = _names(c["covariates"])
    cluster = c["cluster"]
    vce: Dict[str, Any] = {"cluster": cluster} if cluster else {"robust": "robust"}
    weak = {"cluster": cluster} if cluster else {"vcov": "HC1"}
    tail = "".join(f" + {x}" for x in exog)
    head = f"{c['y']} ~ " + "".join(f"{x} + " for x in exog)
    z = " + ".join(instruments)
    formula = f"{head}({c['treat']} ~ {z})"
    steps: List[Dict[str, Any]] = [
        {
            "id": "first_stage",
            "role": "diagnostic",
            "call": "effective_f_test",
            "args": _clean(
                {
                    "endog": c["treat"],
                    "instruments": instruments,
                    "exog": exog,
                    **weak,
                }
            ),
            "gate": [
                {
                    "metric": "F_eff",
                    "op": ">=",
                    "value": {"metric": ["critical_values", "simplified", "0.1"]},
                    "on_fail": "caution",
                    "because": "Olea-Pflueger critical value for a worst-case bias "
                    "of 10%; below it, read the Anderson-Rubin interval",
                }
            ],
        },
        {
            "id": "main",
            "role": "primary",
            "call": "ivreg",
            "args": {"formula": formula, **vce},
        },
        {
            "id": "weak_iv_robust",
            "role": "diagnostic",
            "call": "anderson_rubin_test",
            "args": _clean(
                {
                    "y": c["y"],
                    "endog": c["treat"],
                    "instruments": instruments,
                    "exog": exog,
                    **weak,
                }
            ),
        },
        {
            "id": "reduced_form",
            "role": "variation",
            "call": "regress",
            "args": {"formula": f"{c['y']} ~ {z}{tail}", **vce},
        },
        {
            "id": "ols",
            "role": "variation",
            "call": "regress",
            "args": {"formula": f"{c['y']} ~ {c['treat']}{tail}", **vce},
        },
    ]
    if len(instruments) > 1:
        steps.append(
            {
                "id": "liml",
                "role": "variation",
                "call": "iv",
                "args": {"formula": formula, "method": "liml", **vce},
            }
        )
    return steps


def _rd(c: Dict[str, Any]) -> List[Dict[str, Any]]:
    _need("rd", y=c["y"], running=c["running"])
    cutoff = 0 if c["cutoff"] is None else c["cutoff"]
    covariates = _names(c["covariates"])
    cluster = c["cluster"]
    base = _clean(
        {
            "y": c["y"],
            "x": c["running"],
            "c": cutoff,
            "fuzzy": c["fuzzy"],
            "cluster": cluster,
        }
    )
    steps: List[Dict[str, Any]] = [
        {
            "id": "density",
            "role": "diagnostic",
            "call": "rddensity",
            "args": {"x": c["running"], "c": cutoff},
            "gate": [
                {
                    "metric": "pvalue",
                    "op": ">=",
                    "value": 0.05,
                    "on_fail": "caution",
                    "because": f"density test of manipulation, {_LEVEL}",
                }
            ],
        }
    ]
    if covariates:
        steps.append(
            {
                "id": "balance",
                "role": "diagnostic",
                "call": "rdbalance",
                "args": _clean(
                    {
                        "x": c["running"],
                        "c": cutoff,
                        "covs": covariates,
                        "cluster": cluster,
                    }
                ),
                "gate": [
                    {
                        "metric": "min:pvalue",
                        "op": ">=",
                        "value": round(0.05 / len(covariates), 6),
                        "on_fail": "caution",
                        "because": "covariates are continuous at the cutoff; "
                        f"{_LEVEL} divided by {len(covariates)} covariate(s) "
                        "(Bonferroni)",
                    }
                ],
            }
        )
    steps.append({"id": "main", "role": "primary", "call": "rdrobust", "args": base})
    for sid, change in (
        ("uniform_kernel", {"kernel": "uniform"}),
        ("cer_bandwidth", {"bwselect": "cerrd"}),
        ("quadratic", {"p": 2}),
    ):
        steps.append(
            {
                "id": sid,
                "role": "variation",
                "call": "rdrobust",
                "args": {**base, **change},
            }
        )
    return steps


def _regression(c: Dict[str, Any]) -> List[Dict[str, Any]]:
    _need("regression", y=c["y"], treat=c["treat"])
    covariates = _names(c["covariates"])
    vce: Dict[str, Any] = (
        {"cluster": c["cluster"]} if c["cluster"] else {"robust": "robust"}
    )
    short = f"{c['y']} ~ {c['treat']}"
    full = short + "".join(f" + {x}" for x in covariates)
    steps: List[Dict[str, Any]] = [
        {
            "id": "main",
            "role": "primary",
            "call": "regress",
            "args": {"formula": full, **vce},
        }
    ]
    if covariates:
        steps.append(
            {
                "id": "no_covariates",
                "role": "variation",
                "call": "regress",
                "args": {"formula": short, **vce},
            }
        )
    return steps


_BUILDERS = {"did": _did, "iv": _iv, "rd": _rd, "regression": _regression}

_CHECKPOINTS = {
    "did": "Is the comparison group credible, and is the treatment date right?",
    "iv": "Does the instrument affect the outcome only through the treatment?",
    "rd": "Is the cutoff the only thing that changes at that value?",
    "regression": "Given the covariates, is the treatment as good as random?",
}

_ESTIMAND = {
    "did": "ATT averaged over all treated unit-periods",
    "iv": "LATE for compliers",
    "rd": "average effect at the cutoff",
    "regression": "coefficient on the treatment",
}


def build(design: str, columns: Dict[str, Any], checkpoint: bool) -> Dict[str, Any]:
    """The template protocol of ``design`` as a plain dictionary."""
    steps = _BUILDERS[design](columns)
    if checkpoint:
        first = next(s for s in steps if s["role"] == "primary")
        first["checkpoint"] = _CHECKPOINTS[design]
    treatment: Optional[Any] = {
        "did": columns["cohort"],
        "rd": columns["fuzzy"] or columns["running"],
    }.get(design, columns["treat"])
    return {
        "format": FORMAT,
        "title": "",
        "design": design,
        "question": {
            "outcome": columns["y"],
            "treatment": treatment,
            "estimand": _ESTIMAND[design],
        },
        "steps": steps,
    }


_QUESTION_DESIGNS = {
    "did": "did",
    "event_study": "did",
    "iv": "iv",
    "rd": "rd",
    "regression_discontinuity": "rd",
    "rct": "regression",
    "regression": "regression",
}


def columns_from_question(question: Any) -> Optional[Dict[str, Any]]:
    """``design`` and column roles a ``CausalQuestion`` fixes, or ``None``
    when it does not fix enough to name the primary call."""
    design = _QUESTION_DESIGNS.get(str(getattr(question, "design", "")))
    if design is None:
        return None
    out: Dict[str, Any] = {
        "design": design,
        "y": question.outcome,
        "treat": question.treatment,
        "covariates": list(question.covariates or []) or None,
        "id": question.id,
        "time": question.time,
        "cohort": question.cohort,
        "instruments": list(question.instruments or []) or None,
        "running": question.running_variable,
        "cutoff": question.cutoff,
    }
    ready = {
        "did": out["id"] and out["time"] and out["cohort"],
        "iv": out["instruments"],
        "rd": out["running"] and out["cutoff"] is not None,
        "regression": True,
    }[design]
    return out if ready else None
