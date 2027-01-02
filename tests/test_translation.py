"""Tests for Module 2 — from_stata / from_r translators.

Round-trip dictionary: a representative Stata command per Tier-1
target, plus parser stress tests (comments, options, abbreviations).
"""

from __future__ import annotations

import json

import pytest

from statspai.agent import execute_tool, mcp_handle_request
from statspai.agent._translation import (
    R_FUNCTION_MAP,
    STATA_COMMAND_MAP,
    from_r,
    from_stata,
)
from statspai.agent._translation._stata_lexer import StataParseError
from statspai.agent._translation._stata_lexer import parse as stata_parse


def _rpc(method, params=None, request_id=1):
    msg = {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params or {}}
    return json.loads(mcp_handle_request(json.dumps(msg)))


# ----------------------------------------------------------------------
# Lexer
# ----------------------------------------------------------------------


class TestStataLexer:
    def test_basic_command(self):
        c = stata_parse("regress y x1 x2")
        assert c.command == "regress"
        assert c.varlist == ["y", "x1", "x2"]
        assert c.options == {}

    def test_options_parsed(self):
        c = stata_parse("xtreg y x, fe vce(cluster id)")
        assert c.command == "xtreg"
        assert c.varlist == ["y", "x"]
        assert "fe" in c.options
        assert c.options["fe"] is None
        assert c.options["vce"] == "cluster id"

    def test_nested_parens_dont_break_split(self):
        c = stata_parse("rdrobust y x, kernel(triangular) bwselect(mserd)")
        assert c.options["kernel"] == "triangular"
        assert c.options["bwselect"] == "mserd"

    def test_if_in_extracted(self):
        c = stata_parse("regress y x if year > 2010 in 1/100")
        assert c.if_cond == "year > 2010"
        assert c.in_range == "1/100"
        assert c.varlist == ["y", "x"]

    def test_comments_stripped(self):
        c = stata_parse("regress y x // baseline spec")
        assert c.varlist == ["y", "x"]
        c = stata_parse("regress y x /* TODO */")
        assert c.varlist == ["y", "x"]

    def test_multi_command_rejected(self):
        with pytest.raises(StataParseError):
            stata_parse("reg y x; reg z w")

    def test_empty_rejected(self):
        with pytest.raises(StataParseError):
            stata_parse("")
        with pytest.raises(StataParseError):
            stata_parse("   ")

    def test_prefix_handled(self):
        c = stata_parse("quietly: reg y x")
        assert c.command == "reg"


# ----------------------------------------------------------------------
# Tier-1 translation correctness
# ----------------------------------------------------------------------

#: Round-trip dictionary: (Stata command, expected sp tool, required keys
#: in arguments). Each row asserts the LLM-recoverable shape: which sp
#: function and which arguments. The exact serialisation of options
#: ("hc1" vs "robust") is locked down in dedicated tests below.
TIER1_ROUND_TRIPS = [
    # regress
    ("regress y x1 x2", "regress", {"formula": "y ~ x1 + x2"}),
    (
        "reg wage education experience, robust",
        "regress",
        {"formula": "wage ~ education + experience", "robust": "hc1"},
    ),
    ("regress y x, vce(cluster id)", "regress", {"formula": "y ~ x", "cluster": "id"}),
    # xtreg — targets sp.feols; FE folded into the pyfixest formula (fml)
    ("xtreg y x, fe i(worker)", "feols", {"fml": "y ~ x | worker"}),
    (
        "xtreg y x, fe vce(cluster id) i(id)",
        "feols",
        {"fml": "y ~ x | id", "cluster": "id"},
    ),
    # reghdfe -> sp.hdfe_ols (reghdfe's singleton / dof / t(G-1) rules)
    (
        "reghdfe y x, absorb(id year) cluster(id)",
        "hdfe_ols",
        {"formula": "y ~ x | id + year", "cluster": "id"},
    ),
    (
        "reghdfe wage edu exp, absorb(firm year)",
        "hdfe_ols",
        {"formula": "wage ~ edu + exp | firm + year"},
    ),
    # interacted FE: Stata's # is hdfe_ols's ^; slopes keep i.g#c.x
    (
        "reghdfe y x, absorb(id city#quarter i.ind#i.quarter) vce(cluster ind)",
        "hdfe_ols",
        {"formula": "y ~ x | id + city^quarter + ind^quarter", "cluster": "ind"},
    ),
    (
        "reghdfe y x, absorb(id c.z#quarter fe=firm, savefe) vce(cluster a b)",
        "hdfe_ols",
        {"formula": "y ~ x | id + i.quarter#c.z + firm", "cluster": ["a", "b"]},
    ),
    (
        "reghdfe y x, absorb(id) vce(robust)",
        "hdfe_ols",
        {"formula": "y ~ x | id", "vce": "robust"},
    ),
    # ivreg2
    # Without `small`, ivreg2 / ivregress report large-sample statistics:
    # the call goes to sp.iv, which takes small=False.
    (
        "ivreg2 y x1 (d = z1 z2)",
        "iv",
        {"formula": "y ~ x1 + (d ~ z1 + z2)", "small": False},
    ),
    (
        # without `small`, ivreg2's robust VCE has no N/(N-K) factor:
        # small=False turns the hc1 request into that
        "ivreg2 y x1 x2 (d = z1 z2), robust",
        "iv",
        {"formula": "y ~ x1 + x2 + (d ~ z1 + z2)", "robust": "hc1", "small": False},
    ),
    # Equation punctuation and varlists need no blanks.
    (
        "ivreg2 y x1 (d=z1 z2)x2, robust small",
        "ivreg",
        {"formula": "y ~ x1 + x2 + (d ~ z1 + z2)", "robust": "hc1"},
    ),
    (
        "ivreg2 y x1 x2 (d = z1 z2), robust small",
        "ivreg",
        {"formula": "y ~ x1 + x2 + (d ~ z1 + z2)", "robust": "hc1"},
    ),
    (
        # the pre-Stata-10 command is small-sample by construction
        "ivreg y x1 x2 (d = z1 z2), robust",
        "ivreg",
        {"formula": "y ~ x1 + x2 + (d ~ z1 + z2)", "robust": "hc1"},
    ),
    (
        "ivregress 2sls y (d=i.q) x1 i.g, small",
        "ivreg",
        {"formula": "y ~ x1 + C(g) + (d ~ C(q))", "method": "2sls"},
    ),
    # Stata accepts exogenous regressors after the parenthesised block too.
    (
        "ivregress 2sls y (d = z) x1 x2",
        "iv",
        {"formula": "y ~ x1 + x2 + (d ~ z)", "method": "2sls", "small": False},
    ),
    (
        "ivregress 2sls y x1 (d1 d2 = z1 z2 z3) x2",
        "iv",
        {
            "formula": "y ~ x1 + x2 + (d1 + d2 ~ z1 + z2 + z3)",
            "method": "2sls",
            "small": False,
        },
    ),
    (
        "ivregress y (d = z), cluster(id)",
        "iv",
        {"formula": "y ~ (d ~ z)", "small": False},
    ),
    (
        "ivregress 2sls y x1 (d = z), robust small",
        "ivreg",
        {"formula": "y ~ x1 + (d ~ z)", "method": "2sls", "robust": "hc1"},
    ),
    (
        "ivregress liml y x1 (d = z1 z2), vce(cluster firm)",
        "iv",
        {
            "formula": "y ~ x1 + (d ~ z1 + z2)",
            "method": "liml",
            "cluster": "firm",
            "small": False,
        },
    ),
    (
        "ivreghdfe y x1 x2 (d = z1 z2), absorb(firm year) cluster(firm)",
        "hdfe_ols",
        {
            "formula": "y ~ x1 + x2 | firm + year | d ~ z1 + z2",
            "cluster": "firm",
        },
    ),
    (
        "ivreghdfe y (d1 d2 = z1 z2) x1, absorb(firm city#year) robust",
        "hdfe_ols",
        {"formula": "y ~ x1 | firm + city^year | d1 + d2 ~ z1 + z2", "vce": "robust"},
    ),
    # csdid
    (
        "csdid wage, ivar(worker_id) tvar(year) gvar(first_treat)",
        "callaway_santanna",
        {"y": "wage", "i": "worker_id", "t": "year", "g": "first_treat"},
    ),
    (
        "csdid2 wage, ivar(worker_id) time(year) gvar(first_treat) notyet",
        "callaway_santanna",
        {
            "y": "wage",
            "i": "worker_id",
            "parity": "csdid2",
            "base_period": "universal",
            "control_group": "notyettreated",
        },
    ),
    (
        "stackedev wage lead2 lag0 lag1, cohort(first_treat) time(year) "
        "never_treat(never) unit_fe(worker_id) clust_unit(worker_id) "
        "covariates(education) other_fe(state#year)",
        "hdfe_ols",
        {
            "formula": "wage ~ lead2 + lag0 + lag1 + education | "
            "worker_id^_stack + year^_stack + state^year",
            "cluster": "_stack_cluster",
        },
    ),
    (
        "xtevent wage education, policyvar(treated) panelvar(worker_id) "
        "timevar(year) window(-3 2) norm(-2) vce(cluster state)",
        "xtevent",
        {
            "y": "wage",
            "policy": "treated",
            "panel": "worker_id",
            "time": "year",
            "covariates": ["education"],
            "window": (-3, 2),
            "norm": -2,
            "cluster": "state",
        },
    ),
    (
        "didregress (wage education) (treated), group(worker_id) time(year) "
        "vce(cluster worker_id)",
        "didregress",
        {
            "y": "wage",
            "treat": "treated",
            "group": "worker_id",
            "time": "year",
            "covariates": ["education"],
            "cluster": "worker_id",
        },
    ),
    # did_imputation (Borusyak positional syntax: Y i t Ei)
    (
        "did_imputation y unit period first_treat",
        "did_imputation",
        {
            "y": "y",
            "group": "unit",
            "time": "period",
            "first_treat": "first_treat",
        },
    ),
    # synth
    (
        "synth gdp inflation unemployment, trunit(7) trperiod(1990) "
        "unit(state) time(year)",
        "synth",
        {
            "outcome": "gdp",
            "treated_unit": 7,
            "treatment_time": 1990,
            "unit": "state",
            "time": "year",
        },
    ),
    # areg -> sp.hdfe_ols with areg's degrees of freedom, singletons kept
    (
        "areg y x, absorb(id) vce(cluster id)",
        "hdfe_ols",
        {
            "formula": "y ~ x | id",
            "cluster": "id",
            "drop_singletons": False,
            "absorb_dof": "areg",
        },
    ),
    # rdbwselect
    (
        "rdbwselect y x, c(0.5) bwselect(cerrd)",
        "rdbwselect",
        {"y": "y", "x": "x", "c": 0.5, "bwselect": "cerrd"},
    ),
    # rdrobust
    ("rdrobust y x, c(0.5)", "rdrobust", {"y": "y", "x": "x", "c": 0.5}),
    (
        "rdrobust wage age, c(18) kernel(uniform)",
        "rdrobust",
        {"y": "wage", "x": "age", "c": 18.0, "kernel": "uniform"},
    ),
]


@pytest.mark.parametrize("stata,tool,subset", TIER1_ROUND_TRIPS)
def test_tier1_round_trip(stata, tool, subset):
    out = from_stata(stata)
    assert out["ok"] is True, out
    assert out["tool"] == tool, out
    for k, v in subset.items():
        assert out["arguments"].get(k) == v, (
            f"{stata!r}: arguments[{k!r}] = "
            f"{out['arguments'].get(k)!r}, expected {v!r}"
        )
    # python_code is always non-empty
    assert out["python_code"]
    # JSON-serializable
    json.dumps(out)


class TestStataDispatchPolicy:
    def test_unknown_returns_suggestions(self):
        out = from_stata("xtbreg y x")  # typo of xtreg
        assert out["ok"] is False
        assert "xtreg" in out["suggestions"]

    def test_empty_handled(self):
        out = from_stata("")
        assert out["ok"] is False
        assert "parse_error" in out["error"]

    def test_if_clause_surfaces_note(self):
        out = from_stata("regress y x if year > 2010")
        assert out["ok"] is True
        assert any("query" in n for n in out["notes"])


# ----------------------------------------------------------------------
# R translator
# ----------------------------------------------------------------------

R_ROUND_TRIPS = [
    # feols targets sp.feols; FE / IV live inside the pyfixest formula (fml)
    ("feols(y ~ x, data = df)", "feols", {"fml": "y ~ x"}),
    ("feols(y ~ x | id, data = df)", "feols", {"fml": "y ~ x | id"}),
    (
        'feols(y ~ x | id + year, data = df, cluster = "id")',
        "feols",
        {"fml": "y ~ x | id + year", "cluster": "id"},
    ),
    (
        "feols(y ~ x | id^year | (d ~ z), data = df)",
        "feols",
        {"fml": "y ~ x | id^year | d ~ z"},
    ),
    ("lm(y ~ x + z, data = df)", "regress", {"formula": "y ~ x + z"}),
    (
        'att_gt(yname="y", gname="g", tname="t", idname="id", data=df)',
        "callaway_santanna",
        {"y": "y", "g": "g", "t": "t", "i": "id"},
    ),
    # GLM family — recognised binomial/poisson route to the
    # specialised sp helper.
    ("glm(y ~ x, family = binomial, data = df)", "logit", {"formula": "y ~ x"}),
    (
        'glm(y ~ x, family = binomial(link = "probit"), data = df)',
        "probit",
        {"formula": "y ~ x"},
    ),
    (
        "glm(counts ~ x, family = poisson, data = df)",
        "poisson",
        {"formula": "counts ~ x"},
    ),
    (
        "glm(y ~ x, family = gaussian, data = df)",
        "glm",
        {"formula": "y ~ x", "family": "gaussian"},
    ),
    # Multilevel / GLMM: sp.mixed and sp.melogit read the lme4 formula as it is
    # (in ``y``), random slopes, nesting and factors included.
    (
        "lmer(y ~ x + (1|group), data = df)",
        "mixed",
        {"y": "y ~ x + (1|group)"},
    ),
    (
        "glmer(y ~ x + (1|group), family = binomial, data = df)",
        "melogit",
        {"y": "y ~ x + (1|group)"},
    ),
    # Panel — sp.panel uses keyword args entity/time (not id/time); entity must
    # be supplied (error otherwise) so the test case keeps index=c("id","t").
    (
        'plm(y ~ x, data = df, model = "within", index = c("id", "t"))',
        "panel",
        {"formula": "y ~ x", "entity": "id", "time": "t", "method": "within"},
    ),
    (
        'plm(y ~ x, data = df, model = "random", index = c("id", "t"))',
        "panel",
        {"formula": "y ~ x", "entity": "id", "time": "t", "method": "random"},
    ),
    # MatchIt — the LHS of a matchit formula is the treatment; matchit has
    # no outcome, so ``y`` is left to the caller (``missing_arguments``).
    (
        'matchit(treat ~ x1 + x2, data = df, method = "nearest")',
        "match",
        {
            "treat": "treat",
            "covariates": ["x1", "x2"],
            "method": "nearest",
            "replace": False,
            "n_matches": 1,
            "estimand": "ATT",
        },
    ),
    (
        'matchit(treat ~ x1, data = df, method = "genetic")',
        "match",
        {"treat": "treat", "covariates": ["x1"], "method": "genetic"},
    ),
]


@pytest.mark.parametrize("rcall,tool,subset", R_ROUND_TRIPS)
def test_r_round_trip(rcall, tool, subset):
    out = from_r(rcall)
    assert out["ok"] is True, out
    assert out["tool"] == tool, out
    for k, v in subset.items():
        assert out["arguments"].get(k) == v, (
            f"{rcall!r}: arguments[{k!r}] = "
            f"{out['arguments'].get(k)!r}, expected {v!r}"
        )


class TestRDispatchPolicy:
    def test_unknown_returns_suggestions(self):
        out = from_r("ffeols(y ~ x, data = df)")  # typo
        assert out["ok"] is False
        assert "feols" in out["suggestions"]

    def test_non_function_call_rejected(self):
        out = from_r("y <- x + 1")
        assert out["ok"] is False


class TestEconomistMigrationUseCases:
    def test_reghdfe_and_feols_share_estimand_shape(self):
        stata = from_stata("reghdfe y x1 x2, absorb(firm year) cluster(firm)")
        r = from_r('feols(y ~ x1 + x2 | firm + year, data = df, cluster = "firm")')

        assert stata["ok"] is True, stata
        assert r["ok"] is True, r
        # reghdfe -> sp.hdfe_ols, fixest -> sp.feols: same model and cluster
        assert (stata["tool"], r["tool"]) == ("hdfe_ols", "feols")
        assert stata["arguments"]["formula"] == r["arguments"]["fml"]
        assert stata["arguments"]["cluster"] == r["arguments"]["cluster"]

    def test_csdid_and_att_gt_share_timing_shape(self):
        stata = from_stata(
            "csdid lemp, ivar(countyreal) time(year) " "gvar(first_treat) method(reg)"
        )
        r = from_r(
            'att_gt(yname="lemp", tname="year", idname="countyreal", '
            'gname="first_treat", est_method="reg", data=df)'
        )

        assert stata["ok"] is True, stata
        assert r["ok"] is True, r
        assert stata["tool"] == r["tool"] == "callaway_santanna"
        for key in ("y", "i", "t", "g", "estimator"):
            assert stata["arguments"][key] == r["arguments"][key]

    def test_ivreghdfe_and_feols_iv_share_estimand_shape(self):
        stata = from_stata(
            "ivreghdfe y x1 x2 (d = z1 z2), absorb(firm year) cluster(firm)"
        )
        r = from_r(
            "feols(y ~ x1 + x2 | firm + year | (d ~ z1 + z2), "
            'data=df, cluster="firm")'
        )

        assert stata["ok"] is True, stata
        assert r["ok"] is True, r
        assert (stata["tool"], r["tool"]) == ("hdfe_ols", "feols")
        assert stata["arguments"]["formula"] == r["arguments"]["fml"]
        assert stata["arguments"]["cluster"] == r["arguments"]["cluster"]


# ----------------------------------------------------------------------
# MCP integration: workflow tool dispatch
# ----------------------------------------------------------------------


class TestExecuteToolFromStata:
    def test_via_execute_tool(self):
        out = execute_tool(
            "from_stata", {"command": "reghdfe y x, absorb(id) cluster(id)"}
        )
        assert out["ok"] is True
        assert out["tool"] == "hdfe_ols"
        assert out["source"] == "stata"

    def test_psmatch2_via_execute_tool(self):
        out = execute_tool(
            "from_stata",
            {"command": "psmatch2 d x, out(y) kernel bw(0.06)"},
        )
        assert out["ok"] is True
        assert out["tool"] == "psmatch2"
        assert out["source"] == "stata"
        assert out["arguments"]["method"] == "kernel"
        assert out["arguments"]["bwidth"] == 0.06

    def test_ivreghdfe_via_execute_tool(self):
        out = execute_tool(
            "from_stata",
            {"command": ("ivreghdfe y x (d = z), absorb(id year) cluster(id)")},
        )
        assert out["ok"] is True
        assert out["tool"] == "hdfe_ols"
        assert out["arguments"]["formula"] == "y ~ x | id + year | d ~ z"

    def test_missing_command(self):
        out = execute_tool("from_stata", {})
        assert "error" in out


class TestExecuteToolFromR:
    def test_via_execute_tool(self):
        out = execute_tool("from_r", {"expression": "feols(y ~ x | id, data=df)"})
        assert out["ok"] is True
        assert out["tool"] == "feols"

    def test_missing_expression(self):
        out = execute_tool("from_r", {})
        assert "error" in out


# ----------------------------------------------------------------------
# MCP RPC: tools/list shows them, tools/call dispatches them
# ----------------------------------------------------------------------


class TestRpcSurface:
    def test_translators_in_manifest(self):
        msg = _rpc("tools/list", {})
        names = {t["name"] for t in msg["result"]["tools"]}
        assert "from_stata" in names
        assert "from_r" in names

    def test_translators_dataless(self):
        msg = _rpc("tools/list", {})
        for t in msg["result"]["tools"]:
            if t["name"] in ("from_stata", "from_r"):
                assert (
                    "data_path" not in t["inputSchema"]["required"]
                ), f"{t['name']} should be dataless"

    def test_rpc_translation(self):
        msg = _rpc(
            "tools/call",
            {
                "name": "from_stata",
                "arguments": {"command": "rdrobust y x, c(0)"},
            },
        )
        body = json.loads(msg["result"]["content"][0]["text"])
        assert body["tool"] == "rdrobust"
        assert body["arguments"]["c"] == 0.0


# ----------------------------------------------------------------------
# Tier-2 round-trip dictionary
# ----------------------------------------------------------------------

TIER2_ROUND_TRIPS = [
    # table (Stata 17+) with one row variable and one statistic -> sp.sumstats
    (
        "table g, statistic(mean y x)",
        "sumstats",
        {
            "stats": ["mean"],
            "output": "numeric",
            "vars": ["y", "x"],
            "by": "g",
            "by_labels": {},
        },
    ),
    # sensemakr -> sp.sensemakr: the treatment is listed among the
    # regressors, the group benchmark becomes a labelled dict
    (
        "sensemakr y d x1 x2 x3, treat(d) gbenchmark(x2 x3) gname(pair) kd(1 2)",
        "sensemakr",
        {
            "y": "y",
            "treat": "d",
            "controls": ["x1", "x2", "x3"],
            "benchmark": {"pair": ["x2", "x3"]},
            "kd": [1.0, 2.0],
        },
    ),
    # correlate / pwcorr -> sp.pwcorr; ttest -> sp.ttest
    (
        "correlate y x z",
        "pwcorr",
        {"vars": ["y", "x", "z"], "listwise": True, "output": "dataframe"},
    ),
    ("pwcorr y x, obs", "pwcorr", {"vars": ["y", "x"], "listwise": False, "obs": True}),
    ("ttest y, by(g) unequal", "ttest", {"y": "y", "by": "g", "unequal": True}),
    ("ttest y == x, unpaired", "ttest", {"y": "y", "other": "x", "paired": False}),
    (
        "tabstat y x, statistics(mean sd p50) by(g) nototal",
        "sumstats",
        {"vars": ["y", "x"], "stats": ["mean", "sd", "median"], "by": "g"},
    ),
    # newey -> sp.regress with Stata's N/(N-K); dfuller -> sp.unitroot
    (
        "newey y x1 x2, lag(4)",
        "regress",
        {"formula": "y ~ x1 + x2", "robust": "hac", "hac_lags": 4, "hac_small": True},
    ),
    ("dfuller y, lags(2) trend", "unitroot", {"y": "y", "lags": 2, "trend": "ct"}),
    # summarize / sum2docx -> sp.sumstats
    (
        "summarize y x",
        "sumstats",
        {
            "vars": ["y", "x"],
            "stats": ["n", "mean", "sd", "min", "max"],
            "output": "numeric",
        },
    ),
    (
        "sum2docx y x, stats(N mean(%9.3f) sd min max)",
        "sumstats",
        {
            "vars": ["y", "x"],
            "stats": ["n", "mean", "sd", "min", "max"],
            "output": "numeric",
        },
    ),
    # GLM family
    ("probit y x1 x2", "probit", {"formula": "y ~ x1 + x2"}),
    (
        "logit treated age income, vce(cluster fid)",
        "logit",
        {"formula": "treated ~ age + income", "cluster": "fid"},
    ),
    (
        # an ML command's vce(robust) is N/(N-1), sp's robust='robust'
        "poisson visits age, robust",
        "poisson",
        {"formula": "visits ~ age", "robust": "robust"},
    ),
    ("nbreg counts x1 x2", "nbreg", {"formula": "counts ~ x1 + x2"}),
    (
        "xtnbreg counts x1 x2, fe i(firm) vce(cluster firm) irr",
        "xtnbreg",
        {
            "formula": "counts ~ x1 + x2",
            "entity": "firm",
            "model": "fe",
            "cluster": "firm",
            "irr": True,
        },
    ),
    # Censored regression
    (
        "tobit hours wage kids, ll(0) ul(80)",
        "tobit",
        {"y": "hours", "x": ["wage", "kids"], "ll": 0.0, "ul": 80.0},
    ),
    # Limited outcomes with endogenous regressors
    (
        "ivprobit works age (income = heduc), twostep",
        "ivprobit",
        {
            "y": "works",
            "x": ["age"],
            "endog": ["income"],
            "instruments": ["heduc"],
            "method": "twostep",
        },
    ),
    (
        "ivtobit hours age (wage = exper), ll(0) vce(cluster id)",
        "ivtobit",
        {
            "y": "hours",
            "x": ["age"],
            "endog": ["wage"],
            "instruments": ["exper"],
            "ll": 0.0,
            "ul": None,
            "cluster": "id",
        },
    ),
    (
        "ivpoisson gmm trips income (cost = dist tolls), multiplicative",
        "ivpoisson",
        {
            "y": "trips",
            "x": ["income"],
            "endog": ["cost"],
            "instruments": ["dist", "tolls"],
            "errors": "multiplicative",
        },
    ),
    (
        "etpoisson visits age, treat(insured = age offer) intpoints(32)",
        "etpoisson",
        {
            "y": "visits",
            "x": ["age"],
            "treat": "insured",
            "z": ["age", "offer"],
            "intpoints": 32,
        },
    ),
    (
        "streg age female, distribution(weibull) time frailty(gamma)",
        "survreg",
        {
            "duration": "<stset time>",
            "event": "<stset failure>",
            "x": ["age", "female"],
            "dist": "weibull",
            "frailty": "gamma",
        },
    ),
    # Selection
    (
        "heckman wage education, select(employed = age kids)",
        "heckman",
        {"y": "wage", "x": ["education"], "select": "employed", "z": ["age", "kids"]},
    ),
    (
        "truncreg hours educ exper, ll(0)",
        "truncreg",
        {"y": "hours", "x": ["educ", "exper"], "ll": 0.0},
    ),
    # Generalized linear models
    (
        "glm narr86 pcnv avgsen, family(poisson) scale(x2)",
        "glm",
        {"formula": "narr86 ~ pcnv + avgsen", "family": "poisson", "scale": "x2"},
    ),
    # RD ancillary
    ("rdplot y x, c(0)", "rdplot", {"y": "y", "x": "x", "c": 0.0}),
    (
        "rdplot y x, c(0) p(1) nbins(50 50) ci(95) shade kernel(tri)",
        "rdplot",
        {
            "p": 1,
            "nbins": 50,
            "ci_level": 0.95,
            "shade_ci": True,
            "kernel": "triangular",
        },
    ),
    ("rddensity x, c(0.5)", "rddensity", {"x": "x", "c": 0.5}),
    ("rddensity x, p(1) all", "rddensity", {"x": "x", "p": 1}),
    (
        "rddensity x, bino_w(0.13) bino_nw(1)",
        "rddensity",
        {"x": "x", "bino_w": 0.13, "bino_nw": 1},
    ),
    # Local randomization: wl() / wr() are the window's endpoints, c() is
    # cutoff(); Stata computes no interval unless ci() is given.
    (
        "rdrandinf y x, c(1) wl(0.25) wr(1.75) reps(500)",
        "rdrandinf",
        {"y": "y", "x": "x", "c": 1.0, "wl": 0.25, "wr": 1.75, "n_perms": 500},
    ),
    (
        "rdwinselect x z1 z2, wobs(2) approx",
        "rdwinselect",
        {"x": "x", "covs": ["z1", "z2"], "wobs": 2, "approx": True},
    ),
    ("rdmc y x, c(cut)", "rdmc", {"y": "y", "x": "x", "cutoff_var": "cut"}),
    (
        "rdmcplot y x, c(cut) pvar(pv) pvec(1 2)",
        "rdmcplot",
        {"y": "y", "x": "x", "cutoff_var": "cut", "p": [1, 2]},
    ),
    ("bitest z == 0.3", "bitest", {"y": "z", "p": 0.3}),
    ("bitesti 41 25 1/2", "bitest", {"n": 41, "successes": 25, "p": 0.5}),
    # rdms: cutoff1() / cutoff2() are what sp.stata appends after reading
    # the boundary points from the cvar() variables.
    (
        "rdms y a b tr, cvar(p1 p2) cutoff1(0 30) cutoff2(0 0)",
        "rdms",
        {
            "y": "y",
            "x1": "a",
            "x2": "b",
            "treat": "tr",
            "cutoff1": [0.0, 30.0],
            "cutoff2": [0.0, 0.0],
        },
    ),
    (
        "rdrobust y x, c(10) deriv(1) scalepar(-2)",
        "rdrobust",
        {"deriv": 1, "scalepar": -2.0},
    ),
    # synthetic control and synthetic DiD
    (
        "synth y x1 x2 y(1988) y(1980(1)1985) y(1975&1979), trunit(3) "
        "trperiod(1989) xperiod(1980(1)1988) i(state) t(year)",
        "synth",
        {
            "outcome": "y",
            "unit": "state",
            "time": "year",
            "treated_unit": 3,
            "treatment_time": 1989,
            "method": "classic",
            "v_method": "regression",
            "special_predictors": [
                ("x1", list(range(1980, 1989)), "mean"),
                ("x2", list(range(1980, 1989)), "mean"),
                ("y", 1988, "mean"),
                ("y", list(range(1980, 1986)), "mean"),
                ("y", [1975, 1979], "mean"),
            ],
        },
    ),
    (
        "synth y x1 y(1988), trunit(3) trperiod(1989) nested i(state) t(year)",
        "synth",
        {
            "covariates": ["x1"],
            "special_predictors": [("y", 1988, "mean")],
            "v_method": "nested",
        },
    ),
    (
        "sdid y state year treat, vce(placebo) reps(50) seed(7) method(sc)",
        "sdid",
        {
            "outcome": "y",
            "unit": "state",
            "time": "year",
            "treat": "treat",
            "se_method": "placebo",
            "n_reps": 50,
            "seed": 7,
            "method": "sc",
        },
    ),
    (
        "sdid y state year treat, vce(jackknife) covariates(x, projected)",
        "sdid",
        {"covariates": ["x"], "covariate_method": "projected"},
    ),
    # causal mediation
    (
        "mediate (y x1 i.g) (m x1 i.g, logit) (treat), all",
        "mediate",
        {
            "y": "y",
            "treat": "treat",
            "mediator": "m",
            "covariates": ["x1", "C(g)"],
            "inference": "robust",
            "interaction": True,
            "mediator_model": "logit",
        },
    ),
    (
        "mediate(y x1)(m x1)(treat), nointeraction",
        "mediate",
        {"covariates": ["x1"], "interaction": False, "mediator_model": "linear"},
    ),
    (
        "bacondecomp y treat, ddetail i(id) t(year)",
        "bacon_decomposition",
        {"y": "y", "treat": "treat", "id": "id", "time": "year"},
    ),
    # teffects
    (
        "teffects ipw (y) (treat z1 z2)",
        "ipw",
        {
            "y": "y",
            "treat": "treat",
            "covariates": ["z1", "z2"],
            "estimand": "ATE",
        },
    ),
    (
        "teffects aipw (y z1 z2) (treat z1 z2), ate",
        "aipw",
        {
            "y": "y",
            "treat": "treat",
            "covariates": ["z1", "z2"],
            "estimand": "ATE",
            "cross_fit": False,
            "se_method": "sandwich",
        },
    ),
    (
        "teffects nnmatch (y x1) (treat)",
        "match",
        {
            "y": "y",
            "treat": "treat",
            "covariates": ["x1"],
            "method": "nnmatch",
            "estimand": "ATE",
        },
    ),
    (
        "teffects nnmatch (y x1 x2)(treat), atet nn(2) biasadj(x1) ematch(g) "
        "metric(ivar) vce(robust, nn(3))",
        "match",
        {
            "covariates": ["x1", "x2"],
            "method": "nnmatch",
            "estimand": "ATT",
            "n_matches": 2,
            "bias_adjust": ["x1"],
            "exact": ["g"],
            "metric": "ivariance",
            "vce": "robust",
            "vce_nn": 3,
        },
    ),
    (
        "teffects psmatch (y) (treat x1 x2, logit), atet nn(2)",
        "match",
        {
            "covariates": ["x1", "x2"],
            "distance": "propensity",
            "ties": "all",
            "n_matches": 2,
            "estimand": "ATT",
            "se_method": "abadie_imbens_2016",
        },
    ),
    # Stata psmatch2 migration
    (
        "psmatch2 d x, out(y) n(1) logit",
        "psmatch2",
        {"treat": "d", "outcome": "y", "covariates": ["x"], "neighbor": 1},
    ),
    (
        "psmatch2 d x, kernel kerneltype(epan) bwidth(0.06)",
        "psmatch2",
        {
            "treat": "d",
            "covariates": ["x"],
            "method": "kernel",
            "kernel": "epan",
            "bwidth": 0.06,
        },
    ),
    (
        "psmatch2 d x, radius caliper(0.05) common ai(2)",
        "psmatch2",
        {
            "treat": "d",
            "covariates": ["x"],
            "method": "radius",
            "caliper": 0.05,
            "common_support": "minmax",
            "ai": 2,
        },
    ),
    # Postestimation
    ("margins, dydx(treat)", "margins", {"variables": ["treat"]}),
    ("margins, dydx(*) atmeans", "margins", {"method": "mem"}),
    ("margins, dydx(x1) at(x2=0)", "margins", {"variables": ["x1"], "at": {"x2": 0}}),
    ("marginsplot", "marginsplot", {}),
    ("contrast i.x1", "contrast", {"variable": "x1"}),
    ("test x1 x2", "test", {"hypothesis": "x1 x2", "omitted": "skip"}),
    ("test x1 = x2", "test", {"hypothesis": "x1 = x2", "omitted": "skip"}),
    ("lincom x1 - 2*x2", "lincom", {"expression": "x1 - 2*x2"}),
    ("lincom x1 + x2, level(90)", "lincom", {"expression": "x1 + x2", "alpha": 0.1}),
    ("estat ptrends", "estat", {"test": "ptrends", "print_results": False}),
    # xtset / tsset are intentionally excluded: no sp equivalent, the
    # translator now fails loud with a note pointing at sp.panel / sp.feols.
]


TIER3_ROUND_TRIPS = [
    # 2026-10-28: weakiv and acreg (numbers against Stata 18 in
    # tests/reference_parity/test_ivreport_stata_parity.py)
    (
        "weakiv ivreg2 y w (x = z1 z2), robust null(0.5)",
        "weakrobust",
        {
            "y": "y",
            "endog": "x",
            "instruments": ["z1", "z2"],
            "exog": ["w"],
            "test_vcov": "robust",
            "h0": 0.5,
        },
    ),
    (
        "acreg y x w, spatial latitude(lat) longitude(lon) dist(100)",
        "regress",
        {
            "formula": "y ~ x + w",
            "vce": "conley",
            "conley_lat": "lat",
            "conley_lon": "lon",
            "conley_cutoff": 100.0,
        },
    ),
    # 2026-10-28: felsdvreg -> sp.akm (numbers against Stata felsdvreg in
    # tests/test_stata_translation_akm.py)
    (
        "felsdvreg lnw x, ivar(worker) jvar(firm) feff(ff) peff(pf) xb(xb) "
        "res(r) mover(m) mnum(mn) pobs(po) group(g)",
        "akm",
        {
            "y": "lnw",
            "worker": "worker",
            "firm": "firm",
            "covariates": ["x"],
            "connected": "all",
            "variance": "none",
        },
    ),
    # 2026-10-19: group sequential bounds and wyoung (numbers against Stata
    # 18 in tests/reference_parity/test_group_sequential_stata_parity.py and
    # test_westfall_young_wyoung_parity.py)
    (
        "gsbounds, efficacy(errobfleming) futility(errpocock) nlooks(3) upper",
        "group_sequential",
        {
            "efficacy": "errobfleming",
            "futility": "errpocock",
            "n_looks": 3,
            "side": "upper",
        },
    ),
    (
        "wyoung y1 y2, cmd(regress OUTCOMEVAR d x, robust) familyp(d) "
        "permute(d) reps(1000)",
        "westfall_young",
        {"y": ["y1", "y2"], "treat": "d", "covariates": ["x"], "n_perms": 1000},
    ),
    # 2026-10-19 (numbers against Stata 18: test_stata_translation_extra.py)
    (
        "stcox age female, efron",
        "cox",
        {"duration": "<stset time>", "x": ["age", "female"], "ties": "efron"},
    ),
    (
        "stcrreg age, compete(cause == 2)",
        "finegray",
        {"event": "cause", "cause": 1, "small_sample": True},
    ),
    # 2026-10-20 (numbers against Stata 18:
    # test_stata_translation_stteffects.py)
    (
        "stteffects ipwra (x1 x2) (a x1 x2, probit) (x1, lnormal)",
        "stteffects",
        {
            "treat": "a",
            "covariates": ["x1", "x2"],
            "treat_covariates": ["x1", "x2"],
            "treat_model": "probit",
            "censor_covariates": ["x1"],
            "censor_dist": "lognormal",
            "method": "ipwra",
        },
    ),
    (
        "eventstudyinteract y r0 r1, cohort(g) control_cohort(nt) absorb(i.id i.t)",
        "sun_abraham",
        {"g": "g", "t": "t", "i": "id", "control_cohort": "nt"},
    ),
    (
        "leebounds wage training, select(employed) tight(x)",
        "lee_bounds",
        {
            "y": "wage",
            "treat": "training",
            "selection": "employed",
            "covariates": ["x"],
            "trimming": "leebounds",
        },
    ),
    (
        "med4way y a m c1, yreg(logistic) mreg(logistic) a0(0) a1(1) m(0)",
        "four_way_decomposition",
        {"yreg": "logistic", "mreg": "logistic", "vce": "ml", "m0": 0.0},
    ),
    (
        "power twomeans 0 0.5, sd(2) n(100)",
        "power_ttest",
        {"delta": 0.5, "sd": 2.0, "n": 100.0, "type": "two-sample"},
    ),
    # An introductory course's tests and models (numbers against Stata:
    # tests/reference_parity/test_textbook_syllabus_stata_parity.py)
    ("testparm i.race x1", "test", {"hypothesis": "i.race x1", "omitted": "skip"}),
    ("nlcom _b[x1]/_b[x2]", "nlcom", {"expression": "_b[x1]/_b[x2]"}),
    ("ttesti 10 88 1.1 85", "ttest", {"n": 10, "mean": 88.0, "sd": 1.1, "mu": 85.0}),
    ("prtest d == 0.4", "prtest", {"y": "d", "p": 0.4}),
    ("prtesti 50 0.52 0.4", "prtest", {"n": 50, "proportion": 0.52, "p": 0.4}),
    ("sktest y x, noadjust", "sktest", {"variables": ["y", "x"], "adjust": False}),
    ("swilk y", "swilk", {"variables": ["y"]}),
    (
        "ci proportions d, wilson",
        "ci",
        {"variables": ["d"], "stat": "proportions", "method": "wilson"},
    ),
    ("sdtest y == 5", "sdtest", {"y": "y", "sd0": 5.0}),
    ("sdtesti 10 . 1.14 2", "sdtest", {"n": 10, "sd": 1.14, "sd0": 2.0}),
    ("ztest y, by(g) sd(6)", "ztest", {"y": "y", "by": "g", "sd": 6.0}),
    (
        "ztesti 10 88 0.71 85",
        "ztest",
        {"n": 10, "mean": 88.0, "sd": 0.71, "mu": 85.0},
    ),
    (
        "truncreg y x1 x2, ll(0)",
        "truncreg",
        {"y": "y", "x": ["x1", "x2"], "ll": 0.0},
    ),
    (
        "etregress y x1, treat(d = z1 z2) twostep",
        "etregress",
        {
            "y": "y",
            "x": ["x1"],
            "treatment": "d",
            "z": ["z1", "z2"],
            "method": "twostep",
        },
    ),
    ("pperron y, lags(4) trend", "unitroot", {"test": "pp", "lags": 4, "trend": "ct"}),
    ("kpss y, maxlag(4)", "unitroot", {"test": "kpss", "lags": 4, "trend": "ct"}),
    (
        "dfgls y, maxlag(4)",
        "unitroot",
        {"test": "dfgls", "lags": 4, "max_lags": 4, "common_sample": True},
    ),
    (
        "arima y, ar(1/2) ma(1)",
        "arima",
        {"y": "y", "trend": "c", "method": "innovations_mle"},
    ),
    ("arch y, arch(1) garch(1)", "garch", {"y": "y", "p": 1, "q": 1, "vce": "opg"}),
    # User-written DiD commands (numbers against Stata:
    # tests/reference_parity/test_stata_did_commands_parity.py)
    (
        "drdid y x1 x2, ivar(id) time(year) treatment(d) dripw",
        "drdid",
        {
            "y": "y",
            "treat": "d",
            "time": "year",
            "covariates": ["x1", "x2"],
            "id": "id",
            "est_method": "dr",
            "method": "trad",
        },
    ),
    (
        "did2s y, first_stage(i.id i.year) second_stage(i.d) treatment(d) cluster(id)",
        "gardner_did",
        {"y": "y", "treat": "d", "fe": ["id", "year"], "cluster": "id"},
    ),
    (
        "jwdid y, ivar(id) tvar(year) gvar(g) never",
        "jwdid",
        {"y": "y", "ivar": "id", "tvar": "year", "gvar": "g", "never": True},
    ),
    (
        "csdid_estat event, window(-2 3)",
        "estat",
        {"test": "event", "window": (-2, 3), "print_results": False},
    ),
    # Quantile regression — Stata's quantile() maps to sp.qreg's quantile=
    (
        "qreg y x1 x2, quantile(0.25)",
        "qreg",
        {"formula": "y ~ x1 + x2", "quantile": 0.25},
    ),
    # GEE — xtgee's defaults (exchangeable, model-based covariance, N as
    # the divisor) are written into the call
    (
        "xtgee y x1 x2, i(id) corr(ar 1) vce(robust) nmp",
        "gee",
        {"formula": "y ~ x1 + x2", "id": "id", "corstr": "ar1", "vce": "robust"},
    ),
    ("boxcox y x1 x2", "boxcox", {"formula": "y ~ x1 + x2"}),
    # Fama-MacBeth and robust regression (Gow and Ding pass)
    (
        "xtfmb y x1 x2, lag(2) i(id) t(year)",
        "fama_macbeth",
        {"formula": "y ~ x1 + x2", "time": "year", "lags": 2},
    ),
    (
        "robreg mm y x1 x2, efficiency(95)",
        "robreg",
        {"formula": "y ~ x1 + x2", "method": "mm", "efficiency": 0.95},
    ),
    # Poisson HDFE — absorb is a "+"-joined string (sp.ppmlhdfe's real arg)
    (
        "ppmlhdfe trade gravity, absorb(orig dest year) cluster(orig)",
        "ppmlhdfe",
        {
            "formula": "trade ~ gravity",
            "absorb": "orig + dest + year",
            "cluster": "orig",
        },
    ),
    # Multinomial — targets the dedicated sp.mlogit (base=), not sp.glm
    (
        "mlogit choice age income, baseoutcome(1)",
        "mlogit",
        {
            "formula": "choice ~ age + income",
            # baseoutcome(#) is an outcome value, not a position
            "base_value": 1,
        },
    ),
    ("oprobit grade x1 x2", "oprobit", {"formula": "grade ~ x1 + x2"}),
    ("ologit grade x1 x2", "ologit", {"formula": "grade ~ x1 + x2"}),
    ("cloglog d x1 x2", "cloglog", {"formula": "d ~ x1 + x2"}),
    # tests for comparing distributions
    ("ranksum y, by(g)", "ranksum", {"y": "y", "by": "g"}),
    ("kwallis y, by(g)", "kwallis", {"y": "y", "by": "g"}),
    ("ksmirnov y, by(g)", "ksmirnov", {"y": "y", "by": "g"}),
    ("median y, by(g)", "median_test", {"y": "y", "by": "g"}),
    ("robvar y, by(g)", "robvar", {"y": "y", "by": "g"}),
    ("signrank y = x", "signrank", {"y": "y", "other": "x"}),
    ("spearman x y", "spearman", {"x": "x", "y": "y"}),
    ("ktau x y", "ktau", {"x": "x", "y": "y"}),
    (
        "oneway y g, bonferroni",
        "oneway",
        {"y": "y", "by": "g", "compare": "bonferroni"},
    ),
    ("loneway y g, level(90)", "loneway", {"y": "y", "by": "g", "alpha": 0.1}),
    # Becker and Ichino's pscore / attnd; McCrary's density test
    (
        "pscore d x1 x2, pscore(ps) blockid(b) logit comsup",
        "pscore",
        {
            "treat": "d",
            "covariates": ["x1", "x2"],
            "ps_model": "logit",
            "common_support": True,
        },
    ),
    (
        "attnd y d, pscore(ps) comsup",
        "psmatch2",
        {
            "treat": "d",
            "outcome": "y",
            "pscore": "ps",
            "ties": True,
            "common_support": "treated",
        },
    ),
    (
        "attk y d, pscore(ps) epan bwidth(0.1) comsup",
        "psmatch2",
        {
            "treat": "d",
            "outcome": "y",
            "pscore": "ps",
            "method": "kernel",
            "kernel": "epan",
            "bwidth": 0.1,
            "common_support": "treated",
        },
    ),
    (
        "attr y d, pscore(ps) radius(0.05) comsup",
        "psmatch2",
        {
            "treat": "d",
            "outcome": "y",
            "pscore": "ps",
            "method": "radius",
            "caliper": 0.05,
            "radius_weights": "pairs",
            "common_support": "treated",
        },
    ),
    (
        "atts y d, pscore(ps) blockid(b)",
        "match",
        {"y": "y", "treat": "d", "pscore": "ps", "method": "stratify", "strata": "b"},
    ),
    (
        "DCdensity z, breakpoint(0.5) nograph",
        "mccrary_test",
        {"x": "z", "c": 0.5},
    ),
    # Dynamic panel GMM (xtabond = difference GMM; xtdpdsys = system GMM,
    # which sp.xtdpdsys reproduces with Stata's instrument and H conventions).
    (
        "xtabond y x1 x2, twostep robust i(firm)",
        "xtabond",
        {"y": "y", "x": ["x1", "x2"], "id": "firm", "twostep": True, "robust": True},
    ),
    (
        "xtdpdsys y x1, twostep vce(robust) i(unit)",
        "xtdpdsys",
        {"y": "y", "x": ["x1"], "id": "unit", "twostep": True, "robust": True},
    ),
    # Bunching
    (
        "bunching income, c(50000) bw(2000)",
        "bunching",
        {"running_var": "income", "threshold": 50000.0, "bin_width": 2000.0},
    ),
    # boottest (post-estimation)
    (
        "boottest x1=0, reps(999) cluster(id)",
        "wild_cluster_boot",
        {"variable": "x1", "n_boot": 999, "cluster": "id"},
    ),
    # mi estimate: passes through with a translation note.
    ("mi estimate: reg y x", "mi_estimate", {}),
    # estat: Stata's default written out where sp.estat's differs
    (
        "estat hettest",
        "estat",
        {"test": "hettest", "variables": "fitted", "version": "normal"},
    ),
    ("estat ovtest, rhs", "estat", {"test": "reset", "powers": 4, "rhs": True}),
    ("estat bgodfrey, lags(2) nomiss0", "estat", {"lags": 2, "fill": "drop"}),
    # time series
    ("prais y x, corc", "prais", {"formula": "y ~ x", "method": "corc"}),
    ("corrgram y, lags(5)", "corrgram", {"y": "y", "lags": 5}),
    (
        "lpirf y, exog(g) lags(1/3) step(4) vce(robust)",
        "local_projections",
        {
            "outcome": "y",
            "shock": "g",
            "horizons": 3,
            "lags": 3,
            "common_sample": True,
            "vce": "robust",
            "dfk": False,
        },
    ),  # fmt: skip
    (
        "var y1 y2, lag(1/2) exog(t t2)",
        "var",
        {"variables": ["y1", "y2"], "lags": 2, "exog": ["t", "t2"]},
    ),
    # constrained, nonlinear and multivariate
    (
        "cnsreg y x1 x2, constraints(x1 + x2 = 1 | x1 = 0.3) r",
        "cnsreg",
        {
            "formula": "y ~ x1 + x2",
            "constraints": ["x1 + x2 = 1", "x1 = 0.3"],
            "vce": "robust",
        },
    ),
    (
        "nl (y = {a} + {b}*x^{c}), initial(a 1 b 2 c .5) r",
        "nls",
        {
            "formula": "y ~ {a} + {b}*x^{c}",
            "start": {"a": 1.0, "b": 2.0, "c": 0.5},
            "vce": "robust",
        },
    ),
    (
        "threshold y z, regionvars(x) threshvar(q) trim(15) vce(robust)",
        "threshold",
        {
            "formula": "y ~ z + x",
            "threshold": "q",
            "regime": ["x"],
            "trim": 0.15,
            "vce": "hc0",
        },
    ),
    (
        "xtdpd y y_L1 x1_L1 x2, iv(x2) dgmmiv(y x1, lagrange(2 4)) lgmmiv(y x1) "
        "i(id) t(year) twostep vce(robust)",
        "xtdpdsys",
        {
            "y": "y",
            "id": "id",
            "lags": 1,
            "gmm_lags": (2, 4),
            "time": "year",
            "x": ["x2"],
            "endogenous": ["L1.x1"],
            "endogenous_lags": (2, 4),
            "twostep": True,
            "robust": True,
            "h": 2,
            "iv_equation": "both",
        },
    ),
    (
        "xthtaylor y x1 x2 z1 z2, endog(x2 z2) i(id) vce(robust)",
        "xthtaylor",
        {
            "formula": "y ~ x1 + x2 + z1 + z2",
            "id": "id",
            "endog": ["x2", "z2"],
            "vce": "robust",
        },
    ),
    (
        "pca x1 x2 x3, components(2)",
        "pca",
        {"variables": ["x1", "x2", "x3"], "n_components": 2},
    ),
    (
        "factor x1 x2 x3 x4, ml factors(1)",
        "factor",
        {"variables": ["x1", "x2", "x3", "x4"], "method": "ml", "n_factors": 1},
    ),
    ("var y1 y2, lags(1/3)", "var", {"variables": ["y1", "y2"], "lags": 3}),
    ("varsoc y1 y2, maxlag(6)", "varsoc", {"variables": ["y1", "y2"], "maxlag": 6}),
    ("varlmar, mlag(3)", "estat", {"test": "varlmar", "lags": 3}),
    # Stata counts lags of the levels, sp lagged differences
    (
        "vecrank y1 y2, lags(3) trend(rconstant)",
        "johansen",
        {"variables": ["y1", "y2"], "lags": 2, "trend": "rc"},
    ),
    (
        "vec y1 y2, lags(2) rank(1)",
        "vec",
        {"variables": ["y1", "y2"], "lags": 1, "rank": 1},
    ),
    # panel
    (
        "xtreg y x, re vce(robust) i(id) t(year)",
        "panel",
        {
            "formula": "y ~ x",
            "entity": "id",
            "time": "year",
            "method": "re",
            "ssc": "stata",
            "robust": "robust",
        },
    ),
    ("xtsum y x, i(id)", "xtsum", {"id": "id", "variables": ["y", "x"]}),
    (
        "xtserial y x, output i(id) t(year)",
        "xtserial",
        {"y": "y", "x": ["x"], "id": "id", "time": "year"},
    ),
    (
        "xtregar y x, fe rhotype(tscorr) i(id) t(year)",
        "xtregar",
        {
            "y": "y",
            "x": ["x"],
            "id": "id",
            "time": "year",
            "method": "fe",
            "rhotype": "tscorr",
        },
    ),
    (
        "xttobit y x, ll(0) i(id)",
        "xttobit",
        {"y": "y", "x": ["x"], "id": "id", "ll": 0.0},
    ),
    (
        "xtintreg lo hi x, intpoints(20) i(id)",
        "xtintreg",
        {"y_lower": "lo", "y_upper": "hi", "x": ["x"], "id": "id", "intpoints": 20},
    ),
    (
        "mmqreg y x, absorb(id) q(25) cluster(id)",
        "mmqreg",
        {
            "y": "y",
            "x": ["x"],
            "absorb": ["id"],
            "quantile": 0.25,
            "vce": "cluster",
            "cluster": "id",
        },
    ),
    # regression control method
    (
        "rcm gdp, trunit(9) trperiod(150) counit(4 10/12) placebo(unit cut(2)) "
        "i(region) t(time)",
        "synth",
        {
            "method": "rcm",
            "treated_unit": 9,
            "treatment_time": 150,
            "donors": [4, 10, 11, 12],
            "placebo": True,
            "placebo_cutoff": 2.0,
        },
    ),
    (
        "rcm gdp invest, trunit(9) trperiod(150) method(forward) i(region) t(time)",
        "synth",
        {"method": "rcm", "covariates": ["invest"], "selection": "forward"},
    ),
    # synth with placebo, pretend-date and leave-one-out reports
    (
        "synth2 cigsale beer cigsale(1980), trunit(3) trperiod(1989) "
        "xperiod(1980(1)1988) placebo(unit cut(2) period(1985)) loo "
        "postperiod(1989(1)1995) i(state) t(year)",
        "synth",
        {
            "method": "classic",
            "treated_unit": 3,
            "treatment_time": 1989,
            "v_method": "regression",
            "placebo": True,
            "placebo_cutoff": 2.0,
            "placebo_time": 1985,
            "loo": True,
            "post_periods": [1989, 1990, 1991, 1992, 1993, 1994, 1995],
        },
    ),
    (
        "synth2 cigsale beer, trunit(3) trperiod(1989) preperiod(1980(1)1988) "
        "placebo(unit(1 2 5)) i(state) t(year)",
        "synth",
        {
            "placebo": True,
            "placebo_units": [1, 2, 5],
            "pre_periods": [1980, 1981, 1982, 1983, 1984, 1985, 1986, 1987, 1988],
        },
    ),
    # de Chaisemartin-D'Haultfoeuille commands (numbers against Stata:
    # tests/reference_parity/test_dcdh_textbook_stata_parity.py)
    (
        "twowayfeweights y g t d, type(feTR) weight(w)",
        "twowayfeweights",
        {"y": "y", "group": "g", "time": "t", "treat": "d", "weights": "w"},
    ),
    (
        "xtswitchdid (y x) (d), group(g) neffects(3) i(g) t(t)",
        "did_multiplegt_dyn",
        {
            "y": "y",
            "group": "g",
            "time": "t",
            "treatment": "d",
            "dynamic": 2,
            "normalized": True,
            "controls": ["x"],
        },
    ),
    (
        "did_multiplegt_dyn y g t d, effects(3) placebo(2) normalized",
        "did_multiplegt_dyn",
        {
            "y": "y",
            "group": "g",
            "time": "t",
            "treatment": "d",
            "dynamic": 2,
            "placebo": 2,
            "normalized": True,
            "se_method": "analytic",
            "aggregation": "switchers",
        },
    ),
    (
        "did_had y g t d, effects(2) placebo(1)",
        "did_had",
        {"y": "y", "group": "g", "time": "t", "treat": "d", "effects": 2},
    ),
    (
        "did_multiplegt_stat y g t d, estimator(was) placebo(1) order(2)",
        "did_multiplegt_stat",
        {
            "y": "y",
            "id": "g",
            "time": "t",
            "treat": "d",
            "estimator": "was",
            "placebo": 1,
            "exact_match": False,
            "order": 2,
        },
    ),
    (
        "did_multiplegt_old y g t d, placebo(1) breps(0)",
        "did_multiplegt",
        {"y": "y", "treatment": "d", "placebo": 1, "placebo_sign": "r"},
    ),
    # fuzzydid (numbers against Stata: tests/test_stata_translation_fuzzydid.py)
    (
        "fuzzydid y gt gf t d, did tc nose",
        "fuzzy_did",
        {
            "y": "y",
            "group_change": "gt",
            "group_change_next": "gf",
            "time": "t",
            "treat": "d",
            "estimators": ["did", "tc"],
            "se_method": "none",
        },
    ),
    # 2026-12-15 batch 7 (numbers against Stata 18 in
    # tests/reference_parity/test_stata_translation_p28_parity.py)
    (
        "reg3 (y1 x1 x2) (y2 y1 x3), exog(x4)",
        "three_sls",
        {"instruments": ["x1", "x2", "x3", "x4"]},
    ),
    ("sureg (y1 x1) (y2 x2), isure", "sureg", {"method": "iterative"}),
    (
        "hetregress y x1, het(z1) twostep",
        "hetregress",
        {"formula": "y ~ x1", "het": ["z1"], "method": "twostep"},
    ),
    (
        "asclogit d cost, case(id) alternatives(alt) casevars(inc)",
        "clogit",
        {"group": "id", "alt": "alt", "case_vars": ["inc"]},
    ),
    (
        "cmclogit d cost, casevars(inc)",
        "clogit",
        {"group": "<cmset caseid>", "alt": "<cmset altvar>"},
    ),
    ("gnbreg y x1 x2, lnalpha(z1)", "gnbreg", {"lnalpha": ["z1"]}),
    ("gpoisson y x1 x2", "gpoisson", {"formula": "y ~ x1 + x2"}),
    ("cpoisson y x1, ul(10)", "cpoisson", {"ul": 10}),
    (
        "tnbreg y x1, ll(0) dispersion(constant)",
        "tnbreg",
        {"ll": 0, "dispersion": "constant"},
    ),
    (
        "qcount y x1, quantile(50) repetition(500)",
        "qcount",
        {"quantile": 0.5, "reps": 500},
    ),
    (
        "xtscc y x1, lag(2) fe",
        "panel",
        {"method": "fe", "robust": "driscoll-kraay", "ssc": "stata", "dk_lags": 2},
    ),
    (
        "stintreg x1 x2, interval(lo hi) distribution(weibull)",
        "stintreg",
        {"lower": "lo", "upper": "hi", "dist": "weibull", "metric": "ph"},
    ),
    (
        "cointreg y x1 x2, est(fmols) kernel(bartlett) bwidth(5)",
        "cointreg",
        {"y": "y", "x": ["x1", "x2"], "bandwidth": 5.0},
    ),
    ("hegy4 y, lags(2)", "hegy_test", {"period": 4, "lags": 2}),
    (
        "alpha i1 i2 i3, asis",
        "cronbach_alpha",
        {"items": ["i1", "i2", "i3"], "missing": "pairwise"},
    ),
    ("orthpoly x, degree(3) generate(p1-p3)", "orthpoly", {"degree": 3}),
    ("orthog x1 x2, generate(o1 o2)", "orthog", {"variables": ["x1", "x2"]}),
]


@pytest.mark.parametrize("stata,tool,subset", TIER3_ROUND_TRIPS)
def test_tier3_round_trip(stata, tool, subset):
    out = from_stata(stata)
    assert out["ok"] is True, out
    assert out["tool"] == tool, out
    for k, v in subset.items():
        assert out["arguments"].get(k) == v, (
            f"{stata!r}: arguments[{k!r}] = "
            f"{out['arguments'].get(k)!r}, expected {v!r}"
        )
    json.dumps(out)


class TestTier3EdgeCases:
    def test_mi_estimate_emits_hint(self):
        out = from_stata("mi estimate: reg y x")
        # ``mi estimate: reg`` parses as ``mi`` command (Stata abbreviation
        # parsing) → the handler emits a translation hint instead of
        # silently dropping the inner command.
        assert out["ok"] is True
        assert out["tool"] == "mi_estimate"
        assert any("inner command" in n for n in out["notes"])

    def test_xtabond_without_panel_id_emits_placeholder(self):
        out = from_stata("xtabond y x")
        assert out["ok"] is True
        # Panel id is unknown — handler leaves a placeholder + note.
        assert out["arguments"]["id"] is None
        assert any("xtset" in n for n in out["notes"])

    def test_bunching_default_cutoff(self):
        out = from_stata("bunching income")
        assert out["ok"] is True
        assert out["arguments"]["threshold"] == 0.0

    def test_xtdpdsys_emits_runnable_system_gmm(self):
        # sp.xtdpdsys exists and matches Stata's xtdpdsys (see
        # tests/reference_parity/test_dynpanel_abdata_parity.py); the
        # translator used to fail loud from before system GMM was implemented.
        out = from_stata("xtdpdsys y x1, twostep i(unit)")
        assert out["ok"] is True, out
        assert out["tool"] == "xtdpdsys"
        assert out["python_code"].startswith("sp.xtdpdsys(")


@pytest.mark.parametrize("stata,tool,subset", TIER2_ROUND_TRIPS)
def test_tier2_round_trip(stata, tool, subset):
    out = from_stata(stata)
    assert out["ok"] is True, out
    assert out["tool"] == tool, out
    for k, v in subset.items():
        assert out["arguments"].get(k) == v, (
            f"{stata!r}: arguments[{k!r}] = "
            f"{out['arguments'].get(k)!r}, expected {v!r}"
        )
    json.dumps(out)


class TestTier2EdgeCases:
    def test_heckman_without_select(self):
        out = from_stata("heckman y x")
        assert out["ok"] is False
        assert "select" in out["error"]

    def test_heckman_select_without_a_selection_variable(self):
        # `select(z1 z2)`: selected where the outcome is observed
        out = from_stata("heckman y x, select(z1 z2)")
        assert out["ok"] is True
        assert "select" not in out["arguments"]
        assert out["arguments"]["z"] == ["z1", "z2"]
        # Stata's heckman is maximum likelihood unless `twostep` is given
        assert out["arguments"]["method"] == "ml"

    def test_heckman_malformed_select(self):
        out = from_stata("heckman y x, select(a b = z1 z2)")
        assert out["ok"] is False
        assert "selectvar" in out["error"]

    def test_teffects_unsupported_method(self):
        out = from_stata("teffects ml (y x) (treat)")
        assert out["ok"] is False
        assert "ml" in out["error"]

    def test_xtdidregress_notes_treatment_status_semantics(self):
        out = from_stata("xtdidregress (y) (treated), group(id) time(year)")
        assert out["ok"] is True
        # sp.did(method='twfe') collapses a multi-period panel to a 2x2;
        # the Stata command is a two-way fixed-effects regression
        assert out["tool"] == "didregress"
        assert out["arguments"]["group"] == "id"
        assert out["arguments"]["id"] == "<panel_id>"
        with_panel = from_stata(
            "xtdidregress (y) (treated), group(state) time(year) i(firm)"
        )
        assert with_panel["arguments"]["id"] == "firm"
        plain = from_stata("didregress (y) (treated), group(id) time(year)")
        assert "id" not in plain["arguments"]

    def test_didregress_estimator_options_are_not_dropped(self):
        out = from_stata(
            "didregress (y) (treated), group(id) time(year) wildbootstrap(rseed(1))"
        )
        assert out["untranslated_options"] == ["wildbootstrap"]
        triple = from_stata("didregress (y) (treated), group(id g2) time(year)")
        assert triple["ok"] is False and "ddd" in triple["error"]

    def test_estat_did_subcommands(self):
        assert from_stata("estat gra")["arguments"]["test"] == "granger"
        assert from_stata("estat ptr")["arguments"]["test"] == "ptrends"
        for line in ("estat bdecomp", "estat", "estat ptrends x1"):
            assert from_stata(line)["ok"] is False

    def test_didregress_missing_group_or_time_is_error(self):
        out = from_stata("didregress (y) (treated), group(id)")
        assert out["ok"] is False
        assert "time" in out["error"]

    def test_xtset_handles_time_only_form(self):
        # xtset / tsset have no sp equivalent — the translator must fail
        # loud (ok=False) with a note pointing at sp.panel / sp.feols, not
        # silently emit a dead tool name + placeholder.
        out = from_stata("tsset year")
        assert out["ok"] is False
        assert (
            "panel" in out.get("error", "").lower()
            or "feols" in out.get("error", "").lower()
        )

    def test_tobit_string_bounds_ignored(self):
        # ``ll(.)`` is Stata's missing literal: no limit on that side. Both
        # limits are written out because sp.tobit's own default is ll=0.
        out = from_stata("tobit y x, ll(.) ul(.)")
        assert out["ok"] is True
        assert out["arguments"]["ll"] is None and out["arguments"]["ul"] is None
        assert from_stata("tobit y x, ul(5)")["arguments"]["ll"] is None

    def test_psmatch2_convention_changing_options_emit_notes(self):
        out = from_stata("psmatch2 d x, out(y) probit ate")
        assert out["ok"] is True
        assert out["tool"] == "psmatch2"
        assert any("probit" in note for note in out["notes"])
        # psmatch2's default score is a probit; sp.psmatch2 fits one (1.39)
        assert out["untranslated_options"] == []
        assert out["arguments"]["ps_model"] == "probit"
        # sp.psmatch2 reports the ATU / ATE with ate=True (1.34)
        assert out["arguments"]["ate"] is True

    def test_psmatch2_without_outcome_emits_matched_frame_note(self):
        out = from_stata("psmatch2 d x1 x2, n(1)")
        assert out["ok"] is True
        assert out["tool"] == "psmatch2"
        assert "outcome" not in out["arguments"]
        assert any("matched frame" in note for note in out["notes"])


# ----------------------------------------------------------------------
# Coverage — every Tier-1 entry has a test
# ----------------------------------------------------------------------


class TestStataHandlerCoverage:
    def test_every_handler_has_round_trip(self):
        # Every handler in the dispatch map (de-duped by handler id) must
        # appear in TIER1_ROUND_TRIPS or TIER2_ROUND_TRIPS at least once.
        covered = set()
        import re

        for stata, _, _ in TIER1_ROUND_TRIPS + TIER2_ROUND_TRIPS + TIER3_ROUND_TRIPS:
            head = stata.split()[0]
            # Strip trailing punctuation: ``margins, dydx(...)`` →
            # ``margins`` (the comma is the option-separator, not part
            # of the command name).
            cmd = re.sub(r"[^a-z0-9_].*$", "", head.lower())
            covered.add(cmd)
        # Commands whose contract is a dedicated behaviour test rather than a
        # round-trip (they intentionally do not produce a runnable payload):
        #   xtset / tsset — no sp equivalent; translator fails loud →
        #     test_xtset_handles_time_only_form
        covered.add("xtset")
        #   pstest — reads the variables psmatch2 left in the data, so it
        #     runs in an sp.stata session only →
        #     test_stata_qiu_jiaping_syntax.py::test_pstest_reads_what_psmatch2_left
        covered.add("pstest")
        #   gsdesign — always answered with the two-line recipe (power_ttest
        #     then group_sequential(n_fixed=)) →
        #     test_stata_translation_gsbounds.py::test_refusals_carry_guidance
        covered.add("gsdesign")
        #   xtqreg — always refused, with an executable sp.mmqreg pointer →
        #     test_stata_translation_mmqreg.py::test_xtqreg_refused_with_an_executable_pointer
        covered.add("xtqreg")
        #   lomodrs — always refused, pointing to sp.rescaled_range_test →
        #     test_stata_translation_p28_parity.py::test_qcount_and_refusals
        covered.add("lomodrs")
        # The commands of _stata_limited.py and _stata_panel_gls.py are run and
        # compared with Stata term by term (test_stata_more_commands_parity.py
        # and test_stata_panel_gls_parity.py in reference_parity): a command
        # counts when a file of Stata's results has it.
        import csv
        from pathlib import Path

        fixtures = Path(__file__).parent / "reference_parity" / "_fixtures"
        for name in (
            "stata_more_commands_Stata.csv",
            "stata_panel_gls_Stata.csv",
            "stata_five_commands_Stata.csv",
        ):
            with open(fixtures / name, encoding="utf-8") as handle:
                for row in csv.DictReader(handle, delimiter=";"):
                    if row["term"] != "FAILED":
                        covered.add(row["command"].split()[0].rstrip(","))
        # Each handler should have at least one alias covered.
        handler_to_aliases = {}
        for alias, h in STATA_COMMAND_MAP.items():
            handler_to_aliases.setdefault(id(h), []).append(alias)
        uncovered_handlers = [
            aliases
            for aliases in handler_to_aliases.values()
            if not any(a in covered for a in aliases)
        ]
        assert not uncovered_handlers, (
            f"these handler aliases have no round-trip test: " f"{uncovered_handlers}"
        )


# ----------------------------------------------------------------------
# Structural executability — every translated payload must be runnable
# ----------------------------------------------------------------------
#
# A migration on-ramp that emits a payload the user cannot run is worse than
# none. The fixest bug (tool='fixest' + sp.fixest(formula=...), when sp.fixest
# is a package and feols wants fml=) was one instance; the sweep that followed
# found tobit / heckman / bunching / did_imputation / lmer / glmer / xtdpdsys
# all emitting a non-callable tool or the wrong argument names. This contract
# translates every round-trip command and asserts the emitted (tool, arguments)
# is structurally runnable: the tool resolves to a callable on sp, and every
# REQUIRED parameter of that callable (bar ``data``, injected at dispatch) is
# present in the arguments. A newly-added handler that targets a non-existent
# tool or misnames an argument fails here instead of shipping a dead on-ramp.

#: Tools that legitimately cannot yield a standalone runnable payload from a
#: single command — postestimation acts on a prior fitted result, and setup
#: commands declare structure with no estimator target. Each is exercised by a
#: dedicated behaviour test elsewhere in this file.
_NON_EXECUTABLE_TOOLS = frozenset(
    {
        # postestimation — need a fitted ``result``
        "margins",
        "marginsplot",
        "contrast",
        "test",
        "lincom",
        "nlcom",
        "wild_cluster_boot",
        "mi_estimate",
        "estat",
        # setup / declaration — no estimator target (no-op)
        "xtset",
    }
)


def _tool_param_info(tool):
    """``(named_params, required_params, has_var_keyword)`` for ``sp.<tool>``,
    excluding ``self``/``data``. Returns ``(None, None, None)`` if ``sp.<tool>``
    is not callable — i.e. the translation named a tool an agent cannot run."""
    import inspect

    import statspai as sp

    fn = getattr(sp, tool, None)
    if not callable(fn):
        return None, None, None
    try:
        sig = inspect.signature(fn)
    except (ValueError, TypeError):
        return set(), set(), True
    named, required = set(), set()
    has_kwargs = False
    for name, p in sig.parameters.items():
        if p.kind == p.VAR_KEYWORD:
            has_kwargs = True
            continue
        if p.kind == p.VAR_POSITIONAL or name in ("self", "data"):
            continue
        named.add(name)
        if p.default is p.empty:
            required.add(name)
    return named, required, has_kwargs


def _structural_exec_problems(commands, translate):
    problems = []
    for cmd in commands:
        out = translate(cmd)
        if not out.get("ok"):
            continue  # fail-loud / partial translations are covered elsewhere
        tool = out["tool"]
        if tool in _NON_EXECUTABLE_TOOLS:
            continue
        named, required, has_kwargs = _tool_param_info(tool)
        if named is None:
            problems.append(f"[{cmd}] -> sp.{tool} is NOT callable (dead on-ramp)")
            continue
        args = set(out["arguments"])
        missing = required - args
        if missing:
            problems.append(
                f"[{cmd}] -> sp.{tool} missing required {sorted(missing)} "
                f"(emitted args {sorted(args)})"
            )
        # An emitted arg that is neither a named parameter nor absorbed by
        # **kwargs is silently dropped at dispatch — the translation thinks it
        # set an option that vanishes, so the fit runs with wrong inputs and no
        # error (the ppmlhdfe fe=/absorb=, mlogit, and synth predictors=/
        # covariates= bugs were exactly this). Only flag when the tool has no
        # **kwargs — a **kwargs tool may legitimately forward the arg.
        if not has_kwargs:
            dropped = args - named
            if dropped:
                problems.append(
                    f"[{cmd}] -> sp.{tool} has no such parameter(s) {sorted(dropped)} "
                    f"and no **kwargs — they are SILENTLY DROPPED at dispatch "
                    f"(wrong-results on-ramp)"
                )
    return problems


def test_stata_translations_are_structurally_executable():
    commands = [
        c for c, _, _ in TIER1_ROUND_TRIPS + TIER2_ROUND_TRIPS + TIER3_ROUND_TRIPS
    ]
    problems = _structural_exec_problems(commands, from_stata)
    assert not problems, "dead / unrunnable Stata translations:\n  " + "\n  ".join(
        problems
    )


def test_r_translations_are_structurally_executable():
    commands = [c for c, _, _ in R_ROUND_TRIPS]
    problems = _structural_exec_problems(commands, from_r)
    assert not problems, "dead / unrunnable R translations:\n  " + "\n  ".join(problems)


# ----------------------------------------------------------------------
# Numerical equivalence — the translated call must fit the RIGHT model
# ----------------------------------------------------------------------
#
# Structural checks prove a translation runs with accepted argument names; they
# do not prove the arguments encode the model the command actually specifies.
# A formula-reassembly slip (dropped FE, wrong cluster column, mis-parsed IV)
# or a wrong option value produces an executable payload that fits a DIFFERENT
# model — right shape, wrong numbers. This suite executes each translated
# payload and an INDEPENDENTLY hand-authored reference call for the same model
# on shared data, and asserts the coefficients agree to machine precision.
# Because ``sp.feols`` etc. are separately validated against R/Stata in the
# reference-parity suite, matching the reference call means matching R/Stata.


def _num_df(seed=7, n=1500):
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(seed)
    firm = rng.integers(0, 25, n)
    year = rng.integers(0, 10, n)
    fe = firm * 0.3 + year * 0.2
    z = rng.normal(size=n)
    u = rng.normal(size=n)
    d = 0.8 * z + u + rng.normal(size=n)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    y_star = 1.0 * x1 - 0.5 * x2 + 2.0 * d + fe + u + rng.normal(size=n)
    return pd.DataFrame(
        {
            "y": y_star,
            "hours": np.clip(y_star * 5 + 40, 0, 80),
            "x1": x1,
            "x2": x2,
            "d": d,
            "z": z,
            "firm": firm,
            "year": year,
        }
    )


def _coef_map(tool, args, df):
    """Coefficient dict from a direct ``sp.<tool>`` call — the same numerical
    path ``execute_tool`` dispatches to, called directly so ``.params`` is
    easy to compare."""
    import warnings

    import numpy as np

    import statspai as sp

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = getattr(sp, tool)(data=df, **args)
    params = res.params
    if hasattr(params, "to_dict"):
        return {str(k): float(v) for k, v in params.to_dict().items()}
    return {str(i): float(v) for i, v in enumerate(np.atleast_1d(params))}


def _assert_same_fit(translated, reference, df, label):
    tool_t, args_t = translated
    tool_r, args_r = reference
    ct = _coef_map(tool_t, args_t, df)
    cr = _coef_map(tool_r, args_r, df)
    common = set(ct) & set(cr)
    assert common, f"{label}: no overlapping coefficients ({ct} vs {cr})"
    for k in common:
        assert abs(ct[k] - cr[k]) < 1e-9, (
            f"{label}: coefficient {k!r} differs — translated {ct[k]!r} vs "
            f"reference {cr[k]!r}; the translation fits the wrong model."
        )


#: (command, translate_fn, reference (tool, args)). The reference is authored
#: independently of the handler; a handler that mis-encodes the model diverges.
_NUMERIC_CASES = [
    (
        "reghdfe y x1 x2, absorb(firm year) cluster(firm)",
        "stata",
        ("hdfe_ols", {"formula": "y ~ x1 + x2 | firm + year", "cluster": "firm"}),
    ),
    (
        "xtreg y x1, fe i(firm) vce(cluster firm)",
        "stata",
        ("feols", {"fml": "y ~ x1 | firm", "cluster": "firm"}),
    ),
    (
        "ivreghdfe y x1 (d = z), absorb(firm) cluster(firm)",
        "stata",
        ("hdfe_ols", {"formula": "y ~ x1 | firm | d ~ z", "cluster": "firm"}),
    ),
    (
        "feols(y ~ x1 + x2 | firm + year, data=df, cluster=~firm)",
        "r",
        ("feols", {"fml": "y ~ x1 + x2 | firm + year", "cluster": "firm"}),
    ),
    (
        "ppmlhdfe hours x1, absorb(firm year)",
        "stata",
        ("ppmlhdfe", {"formula": "hours ~ x1", "absorb": "firm + year"}),
    ),
]


@pytest.mark.parametrize(
    "command,channel,reference",
    _NUMERIC_CASES,
    ids=[c[0][:32] for c in _NUMERIC_CASES],
)
def test_translation_fits_the_right_model(command, channel, reference):
    if reference[0] == "feols":
        pytest.importorskip(
            "pyfixest", reason="sp.feols is backed by the optional [fixest] extra"
        )
    df = _num_df()
    translate = from_stata if channel == "stata" else from_r
    out = translate(command)
    assert out["ok"], f"{command}: translation failed: {out}"
    _assert_same_fit((out["tool"], out["arguments"]), reference, df, command)


def test_cross_translator_hdfe_agrees_numerically():
    """The two independent translators must agree on the numbers for the same
    model: Stata ``reghdfe`` and R ``feols`` of an identical HDFE spec produce
    the same coefficients. A bug in either reassembly path shows up as a
    divergence here."""
    pytest.importorskip(
        "pyfixest", reason="sp.feols is backed by the optional [fixest] extra"
    )
    df = _num_df()
    s = from_stata("reghdfe y x1 x2, absorb(firm year) cluster(firm)")
    r = from_r("feols(y ~ x1 + x2 | firm + year, data=df, cluster=~firm)")
    _assert_same_fit(
        (s["tool"], s["arguments"]),
        (r["tool"], r["arguments"]),
        df,
        "reghdfe vs feols",
    )


# ----------------------------------------------------------------------
# python_code ↔ arguments round-trip — copy-paste must match dispatch
# ----------------------------------------------------------------------
#
# Each translation emits BOTH a ``python_code`` string (for an LLM to paste
# into a chat reply) AND a structured ``arguments`` dict (for an LLM to
# dispatch via tools/call). An agent following one path and a user following
# the other must reach the same model. The previous round of fixes caught
# a real divergence here: ``_h_glm_like`` was writing ``args["robust"]`` but
# leaving it out of ``python_code`` — copy-paste ran the wrong model while
# dispatch ran the right one, with no error from either path. This contract
# parses the emitted code back to a dict and asserts equality with the
# structured ``arguments``, mod the data carrier (``data=df``).


def _parse_python_call(code):
    """Parse ``sp.fn(args..., kw=val)`` and return (tool, kwargs) where every
    value is a plain Python value. Returns None on parse failure or a
    placeholder / comment snippet.
    """
    import ast

    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError:
        return None
    if not tree.body or not isinstance(tree.body[0], ast.Expr):
        return None
    call = tree.body[0].value
    if not isinstance(call, ast.Call):
        return None
    f = call.func
    if isinstance(f, ast.Name):
        tool = f.id
    elif isinstance(f, ast.Attribute):
        tool = f"sp.{f.attr}"
    else:
        return None
    out = {}

    def _val(v):
        if isinstance(v, (ast.List, ast.Dict, ast.Tuple, ast.Set)):
            try:
                return ast.literal_eval(v)
            except Exception:
                return ast.unparse(v)
        if isinstance(v, ast.Constant):
            return v.value
        if isinstance(v, ast.Name):
            return v.id
        if (
            isinstance(v, ast.UnaryOp)
            and isinstance(v.op, ast.USub)
            and isinstance(v.operand, ast.Constant)
        ):
            return -v.operand.value
        return ast.unparse(v)

    for k in call.keywords or []:
        if k.arg is None:
            continue
        out[k.arg] = _val(k.value)
    import inspect

    try:
        sig = inspect.signature(
            getattr(__import__("statspai"), tool.removeprefix("sp."), None)
        )
    except Exception:
        sig = None
    params = list(sig.parameters.values()) if sig else []
    for pos, a in enumerate(call.args):
        if pos < len(params):
            out[params[pos].name] = _val(a)
        else:
            out[f"_pos{pos}"] = _val(a)
    return tool, out


def _code_args_agree(payload, *, allow_postest=False):
    """Assert python_code and arguments describe the same ``sp.<tool>`` call.

    A few tools (margins / contrast / test / boottest / wild_cluster_boot) take
    a fitted result as a positional argument, so ``python_code`` references
    ``result`` while ``arguments`` does not — the agent is expected to pipe
    the result in. That is a partial translation by design; pass
    ``allow_postest=True`` to allow that asymmetry. Otherwise every
    key in args must appear in code with the same value (and vice versa
    for keys in code that are not the data carrier).
    """
    code = payload.get("python_code", "")
    if not code or code.lstrip().startswith("#"):
        return  # placeholder / comment snippet
    parsed = _parse_python_call(code)
    if parsed is None:
        return
    tool, code_args = parsed
    expected_tool = f"sp.{payload['tool']}"
    if tool != expected_tool:
        raise AssertionError(
            f"{payload.get('python_code', '')!r}: tool mismatch — "
            f"python_code calls {tool!r} but arguments target {expected_tool!r}."
        )
    args = dict(payload["arguments"])
    args.pop("data", None)
    code_args.pop("data", None)
    # Allow postestimation tools (margins / contrast / test / wild_cluster_boot):
    # they take a fitted ``result`` as the first argument in python_code while
    # args has no ``result`` key (the agent pipes the previous estimator's
    # result_id in). Match either positional ``_pos0`` or keyword ``result``.
    if allow_postest:
        # The piped-in fit is the literal ``result`` in whichever parameter
        # takes it (``result`` for margins / test, ``margins_df`` for
        # marginsplot, or an unnamed positional).
        for key in [k for k, v in code_args.items() if v == "result"]:
            code_args.pop(key)
    for k, v in code_args.items():
        if k.startswith("_pos"):
            # Extra positional with no parameter name — can't match. Skip
            # unless the handler explicitly named it elsewhere.
            continue
        if k not in args:
            raise AssertionError(
                f"{code!r}: key {k!r}={v!r} present in python_code but not "
                f"in arguments (args={args})."
            )
        if args[k] != v:
            raise AssertionError(
                f"{code!r}: key {k!r} mismatch — python_code has {v!r}, "
                f"arguments has {args[k]!r}."
            )
    for k, v in args.items():
        if k not in code_args:
            raise AssertionError(
                f"{code!r}: key {k!r}={v!r} present in arguments but not "
                f"in python_code (code_args={code_args})."
            )


@pytest.mark.parametrize(
    "command,channel",
    [
        *[
            (c[0], "stata")
            for c in TIER1_ROUND_TRIPS + TIER2_ROUND_TRIPS + TIER3_ROUND_TRIPS
        ],
        *[(c[0], "r") for c in R_ROUND_TRIPS],
    ],
    ids=lambda x: x if isinstance(x, str) else x[:50],
)
def test_python_code_and_arguments_describe_the_same_call(command, channel):
    """For every (non-postest) translation, parsing the emitted ``python_code``
    back to kwargs must equal the structured ``arguments`` dict — a copy-paste
    user and a dispatch user reach the same model."""
    translate = from_stata if channel == "stata" else from_r
    out = translate(command)
    if not out.get("ok"):
        return
    POSTEST = {
        "margins",
        "marginsplot",
        "contrast",
        "test",
        "lincom",
        "nlcom",
        "wild_cluster_boot",
        "estat",
        "mi_estimate",
    }
    allow = out.get("tool") in POSTEST
    _code_args_agree(out, allow_postest=allow)


# ----------------------------------------------------------------------
# Unified 4-channel sweep — one test, one failure path
# ----------------------------------------------------------------------
#
# Translation trust has four faces; running them as a single sweep gives a
# unified failure message that points at the exact channel that broke,
# rather than four separate test failures. A bug that affects multiple
# channels (e.g. plm signature drift surfaced as both a "dispatch" failure
# and an "args↔code" failure) is now reported once, with the deepest channel
# that actually caught it.
#
# Order matches the trust chain:
#   1. dispatchable   — the tool is callable and the payload runs.
#   2. lossless        — no required arg is silently dropped.
#   3. consistent     — python_code and arguments describe the same call.
#   4. self-consistent — the emitted code can be parsed back to its keys.
#
# Numerical equivalence (the fourth trust contract, in a separate suite)
# is excluded here because it needs synthetic data; this sweep is
# structural-only so it runs in microseconds across every command.


POSTEST_TOOLS = {
    "margins",
    "marginsplot",
    "contrast",
    "test",
    "lincom",
    "nlcom",
    "wild_cluster_boot",
    "mi_estimate",
    "estat",
}


def _channel_dispatchable(out, df):
    """Channel 1: payload is dispatchable — tool exists, args accepted, runs."""
    if out.get("tool") in POSTEST_TOOLS:
        return  # partial translations handled by postest allowlist
    import statspai as sp

    tool = out["tool"]
    fn = getattr(sp, tool, None)
    if fn is None or not callable(fn):
        raise AssertionError(
            f"channel=dispatchable: sp.{tool} is not callable — "
            f"the translated tool name is a dead on-ramp."
        )
    import inspect
    import warnings

    try:
        takes_data = "data" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        takes_data = True
    # a computation from its arguments alone (`power twomeans` ->
    # sp.power_ttest) is dispatched without a data frame
    data_kw = {"data": df} if takes_data else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            res = fn(**data_kw, **out["arguments"])
        except TypeError as e:
            raise AssertionError(
                f"channel=dispatchable: sp.{tool}(**{out['arguments']}) raised "
                f"TypeError — {e}. An argument name is likely wrong or a required "
                f"kwarg is missing."
            ) from None
        except Exception:
            # Numerical / convergence errors are not the dispatch channel's
            # concern — they belong to numerical faithfulness.
            return


def _channel_lossless(out):
    """Channel 2: no arg name in arguments is silently dropped by dispatch."""
    if out.get("tool") in POSTEST_TOOLS:
        return
    import inspect

    import statspai as sp

    tool = out["tool"]
    fn = getattr(sp, tool, None)
    if fn is None:
        return
    try:
        sig = inspect.signature(fn)
    except (ValueError, TypeError):
        return
    has_var_kwargs = any(p.kind == p.VAR_KEYWORD for p in sig.parameters.values())
    if has_var_kwargs:
        return  # unknown kwargs land in **kwargs; only the structural test
        # (channel 3) can catch silent drops there.
    accepted = {
        p.name
        for p in sig.parameters.values()
        if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
    }
    unknown = set(out["arguments"]) - accepted - {"data"}
    assert not unknown, (
        f"channel=lossless: tool sp.{tool} rejects {sorted(unknown)} (no "
        f"**kwargs to absorb them). One of those args is being silently dropped "
        f"at dispatch — the call shape looks runnable but fits a different model."
    )


def _channel_consistent(out):
    """Channel 3: python_code and arguments describe the same call.

    Both must be derivable from one another. A divergence means a user
    who copy-pastes the python_code gets a different model than a user who
    dispatches (tool, arguments).
    """
    allow = out.get("tool") in POSTEST_TOOLS
    _code_args_agree(out, allow_postest=allow)


def _channel_self_consistent(out):
    """Channel 4: the emitted python_code can be parsed back to its keys.

    This is the lightest channel — it just confirms the code is syntactically
    a real sp.<tool> call with extractable kwargs. Catches malformed strings,
    placeholder snippets that were never real code, etc.
    """
    code = out.get("python_code", "")
    if not code or code.lstrip().startswith("#"):
        if out.get("tool") in POSTEST_TOOLS:
            return
        raise AssertionError(
            f"channel=self_consistent: python_code is a placeholder/comment: "
            f"{code!r} — the translator emitted no runnable call."
        )
    parsed = _parse_python_call(code)
    if parsed is None:
        raise AssertionError(
            f"channel=self_consistent: python_code is not parseable: {code!r}"
        )


#: Same dataset shape used by the numerical-equivalence contract — built
#: lazily so the sweep is cheap on commands that don't need a dataframe.
def _sweep_df():
    import pandas as pd

    return _num_df()


@pytest.mark.parametrize(
    "command,channel",
    [
        *[
            (c[0], "stata")
            for c in TIER1_ROUND_TRIPS + TIER2_ROUND_TRIPS + TIER3_ROUND_TRIPS
        ],
        *[(c[0], "r") for c in R_ROUND_TRIPS],
    ],
    ids=lambda x: x if isinstance(x, str) else x[:50],
)
def test_unified_translation_trust_sweep(command, channel):
    """For every (non-postest) translation, all four trust channels must
    pass: dispatchable, lossless, consistent, self-consistent. A single
    failure points at the violated channel; if multiple channels break, we
    surface all of them so the regression can be diagnosed in one read."""
    translate = from_stata if channel == "stata" else from_r
    out = translate(command)
    if not out.get("ok"):
        # translators already fail-loud with suggestions; covered by the
        # existing dispatch-policy tests. Skip — nothing for the sweep to
        # verify.
        return
    failures: list = []
    for name, fn in (
        ("self_consistent", _channel_self_consistent),
        ("dispatchable", _channel_dispatchable),
        ("lossless", _channel_lossless),
        ("consistent", _channel_consistent),
    ):
        try:
            if name == "dispatchable":
                fn(out, _sweep_df())
            else:
                fn(out)
        except AssertionError as e:
            failures.append(str(e))
    assert not failures, (
        f"translation trust sweep failed for {command!r} on "
        f"{len(failures)} channel(s):\n  " + "\n  ".join(failures)
    )


# ----------------------------------------------------------------------
# Known-issue guard: silent dead on-ramps in input validation
# ----------------------------------------------------------------------
#
# The dispatchable contract checks that ``sp.<tool>(**args)`` is callable
# with the *form* of the args — it does not (and cannot) verify that the
# referenced columns exist on the data the user eventually supplies. Two
# specific commands were observed to return ``ok=True`` despite pointing
# at columns that the data does not have:
#
#   1. ``reghdfe y x, absorb(no_such_col) cluster(no_such_col)``
#   2. ``feols(y ~ x | no_such_method, data=df)``
#
# In both cases the user copy-pastes the emitted python_code, the call
# fails at fit time with a KeyError / NameError deep inside pyfixest, and
# the *translation* said everything was fine. The migration-trust surface
# is a contract to translate what the user wrote, not a polite way to
# say yes while dropping the assertion.
#
# These tests are xfail with a strict reason. When the handler-side
# validation lands (in a separate fix), they flip green and signal the
# regression is closed.
#


@pytest.mark.xfail(
    reason=(
        "Translation handler does not yet validate referenced columns / "
        "method names against the user's data. The emitted code fits but "
        "later raises KeyError / NameError at fit time, after the user "
        "trusts the ok=True. Fix: from_stata / from_r should fail loud "
        "with a column-missing / method-not-valid error when the "
        "command references identifiers that have no correspondence in "
        "sp's estimator argument vocabulary."
    ),
    strict=True,
)
@pytest.mark.parametrize(
    "command,channel",
    [
        ("reghdfe y x, absorb(no_such_col) cluster(no_such_col)", "stata"),
        ("feols(y ~ x | no_such_method, data=df)", "r"),
    ],
    ids=lambda x: x if isinstance(x, str) else x[:50],
)
def test_translation_does_not_silently_succeed_on_invalid_input(command, channel):
    """Once the handler-side input validation lands, both translations must
    return ok=False with a column-missing / method-not-valid error rather
    than silently emitting a dead on-ramp the user only discovers at fit
    time."""
    translate = from_stata if channel == "stata" else from_r
    out = translate(command)
    assert out.get("ok") is False, (
        f"{command!r}: translator returned ok=True despite an unresolvable "
        f"reference ({out.get('arguments', {})!s}) — the user copy-pastes "
        f"the code and the call fails at fit time. Expected ok=False with an "
        f"actionable error."
    )
    # When fix lands, the error must point the user somewhere useful.
    err = out.get("error", "")
    assert err, f"{command!r}: ok=False but no error message"


class TestStataIVTranslationRuns:
    """Translated IV calls must be runnable and reproduce the direct fit.

    The IV handlers used to join multi-variable lists with spaces
    (``y ~ x1 x2 + (d ~ z1 z2)``), which ``sp.ivreg`` rejects, and refused
    exogenous regressors written after the parenthesised block.
    """

    @pytest.fixture(scope="class")
    def card(self):
        import statspai as sp

        return sp.datasets.card_1995()

    @pytest.mark.parametrize(
        "line,direct",
        [
            (
                "ivregress 2sls lwage (educ = nearc4 nearc2) exper expersq, "
                "vce(robust) small",
                (
                    "lwage ~ exper + expersq + (educ ~ nearc4 + nearc2)",
                    {"robust": "hc1"},
                ),
            ),
            (
                "ivreg2 lwage exper (educ black = nearc4 nearc2 south), small",
                ("lwage ~ exper + (educ + black ~ nearc4 + nearc2 + south)", {}),
            ),
        ],
    )
    def test_translated_code_reproduces_direct_fit(self, card, line, direct):
        import numpy as np

        import statspai as sp

        out = from_stata(line)
        assert out["ok"], out
        translated = eval(out["python_code"], {"sp": sp, "df": card})
        formula, kwargs = direct
        reference = sp.ivreg(formula, data=card, **kwargs)
        np.testing.assert_allclose(
            translated.params.to_numpy(), reference.params.to_numpy(), rtol=1e-12
        )
        np.testing.assert_allclose(
            translated.std_errors.to_numpy(),
            reference.std_errors.to_numpy(),
            rtol=1e-12,
        )

    @pytest.mark.parametrize(
        "line",
        [
            "ivregress 2sls y x1",
            "ivregress 2sls y (d = ) x1",
            "ivregress 2sls (d = z) x1",
            "ivregress 2sls y (d = z) (e = w)",
        ],
    )
    def test_malformed_iv_varlist_names_the_command(self, line):
        out = from_stata(line)
        assert out["ok"] is False
        assert "could not parse ivregress syntax" in out["error"]

    def test_small_convention_note_only_without_small(self):
        # Without `small`, 2SLS and LIML have an exact large-sample
        # counterpart whatever the VCE: sp.iv(small=False).
        for line in (
            "ivregress 2sls y (d = z) x, vce(robust)",
            "ivregress 2sls y (d = z) x",
            "ivregress 2sls y (d = z) x, vce(cluster g)",
            "ivregress liml y (d = z) x, vce(robust)",
            "ivreg2 y (d = z) x",
        ):
            out = from_stata(line)
            assert out["tool"] == "iv" and out["arguments"]["small"] is False, line
            assert not any("sqrt(N/(N-K))" in n for n in out["notes"]), line
            assert out["untranslated_options"] == [], line
        # GMM has one too since sp.iv(method='gmm') takes small=False
        # (numbers: tests/reference_parity/test_iv_gmm_stata_parity.py).
        gmm_robust = from_stata("ivregress gmm y (d = z) x, vce(robust)")
        assert gmm_robust["arguments"]["robust"] == "hc1"
        assert gmm_robust["arguments"]["small"] is False
        gmm_cluster = from_stata("ivregress gmm y (d = z) x, vce(cluster g)")
        assert gmm_cluster["arguments"]["small"] is False
        for out in (gmm_robust, gmm_cluster):
            assert not any("sqrt(N/(N-K))" in n for n in out["notes"])
            assert out["untranslated_options"] == []
        for line in (
            "ivregress 2sls y (d = z) x, vce(robust) small",
            "ivregress 2sls y (d = z) x, small",
            "ivreg y (d = z) x",
        ):
            out = from_stata(line)
            assert not any("sqrt(N/(N-K))" in n for n in out["notes"]), line
            assert out["untranslated_options"] == [], line


def test_translated_reghdfe_runs_and_matches_the_direct_call():
    """The emitted python_code must run as is (1.32 left Stata's ``a#b`` in
    the formula: a SyntaxError), and give the same fit as the direct call."""
    import numpy as np
    import pandas as pd

    import statspai as sp

    rng = np.random.default_rng(3)
    n = 400
    df = pd.DataFrame(
        {
            "id": rng.integers(0, 40, n),
            "city": rng.integers(0, 5, n),
            "quarter": rng.integers(0, 4, n),
            "ind": rng.integers(0, 12, n),
            "x": rng.normal(size=n),
        }
    )
    df["y"] = 0.5 * df.x + rng.normal(size=n)
    out = from_stata(
        "reghdfe y x, absorb(id city#quarter ind#quarter) vce(cluster ind)"
    )
    res = eval(out["python_code"], {"sp": sp, "df": df})
    ref = sp.hdfe_ols("y ~ x | id + city^quarter + ind^quarter", df, cluster="ind")
    assert float(res.coef["x"]) == float(ref.coef["x"])
    assert float(res.se["x"]) == float(ref.se["x"])


@pytest.mark.parametrize("cmd,func", [("permute", "ri_test"), ("esttab", "etable")])
def test_untranslated_commands_point_to_the_statspai_function(cmd, func):
    out = from_stata(f"{cmd} a b, reps(5)")
    assert out["ok"] is False
    assert func in out["statspai_functions"]
    assert f"sp.{func}" in out["error"]


def test_sum2docx_using_writes_to_the_named_file():
    out = from_stata('sum2docx y x using "t1.docx", replace stats(N mean sd)')
    assert out["ok"] and out["arguments"]["output"] == "t1.docx"
    assert out["arguments"]["stats"] == ["n", "mean", "sd"]


class TestVarlistAbbreviations:
    """Stata wildcards / ranges name dataset columns (1.32 left ``t2pre*`` in
    the formula, where ``*`` reads as an interaction: ok=True, wrong model)."""

    COLS = ["y", "t2pre6", "t2pre5", "t2pre2", "t2current", "t2post1", "t2post4", "id"]

    def test_refused_without_columns(self):
        for cmd in (
            "reghdfe y t2pre* t2current, absorb(id)",
            "regress y t2pre6-t2post1",
        ):
            out = from_stata(cmd)
            assert out["ok"] is False
            assert "columns=" in out["error"]

    def test_wildcard_and_range_expand_in_dataset_order(self):
        a = from_stata(
            "reghdfe y t2pre* t2current t2post*, absorb(id)", columns=self.COLS
        )
        assert a["arguments"]["formula"] == (
            "y ~ t2pre6 + t2pre5 + t2pre2 + t2current + t2post1 + t2post4 | id"
        )
        b = from_stata("regress y t2pre5-t2post1", columns=self.COLS)
        assert b["arguments"]["formula"] == "y ~ t2pre5 + t2pre2 + t2current + t2post1"

    def test_no_match_and_bad_range_fail_loudly(self):
        assert (
            "matches no column"
            in from_stata("regress y z*", columns=self.COLS)["error"]
        )
        assert (
            "dataset order"
            in from_stata("regress y t2post4-t2pre6", columns=self.COLS)["error"]
        )

    def test_sp_stata_expands_against_its_data(self):
        import numpy as np
        import pandas as pd

        import statspai as sp

        rng = np.random.default_rng(0)
        df = pd.DataFrame(rng.normal(size=(200, 3)), columns=["y", "x1", "x2"])
        a = sp.stata("regress y x*", data=df)
        b = sp.regress("y ~ x1 + x2", data=df)
        np.testing.assert_allclose(a.params.to_numpy(), b.params.to_numpy())


# ---------------------------------------------------------------------------
# R calls of "Causal Inference in R" (Barrett, D'Agostino McGowan, Gerke).
# Before the October 2026 pass each of these translated "ok" to a call that
# was not the R one.
# ---------------------------------------------------------------------------


def test_r_lm_weights_reach_the_code():
    out = from_r("lm(y ~ x, data = d, weights = w_att)")
    assert out["arguments"]["weights"] == "w_att"
    assert out["python_code"] == "sp.regress('y ~ x', data=df, weights='w_att')"


@pytest.mark.parametrize(
    "family,tool",
    [
        ("binomial", "logit"),
        ("binomial()", "logit"),
        ('"binomial"', "logit"),
        ("stats::binomial()", "logit"),
        ('binomial("probit")', "probit"),
        ('binomial(link = "probit")', "probit"),
        ("poisson()", "poisson"),
    ],
)
def test_r_glm_family_spellings(family, tool):
    out = from_r(f"glm(y ~ x, data = d, family = {family})")
    assert out["ok"] and out["tool"] == tool
    # R's standard errors use the expected information, which is not the observed
    # one for a non-canonical link
    info = ", information='expected'" if tool == "probit" else ""
    assert out["python_code"] == f"sp.{tool}('y ~ x', data=df{info})"


def test_r_glm_links_quasi_families_and_weights():
    out = from_r('glm(y ~ x, data = d, family = Gamma(link = "log"))')
    assert out["python_code"] == (
        "sp.glm('y ~ x', data=df, family='gamma', link='log', information='expected')"
    )
    out = from_r("glm(y ~ x, data = d, weights = w, family = quasibinomial())")
    # the dispersion behind the standard errors is part of the call
    assert out["python_code"] == (
        "sp.glm('y ~ x', data=df, family='binomial', scale='x2', weights='w')"
    )
    out = from_r("glm(y ~ x, data = d, family = tweedie(1.5))")
    assert out["ok"] is False


def test_r_arguments_that_change_the_estimate_leave_a_trace():
    out = from_r("lm(y ~ x, data = d, subset = z > 0)")
    assert out["untranslated_arguments"] == ["subset"]
    assert any("subset" in n for n in out["notes"])
    # an expression is not a column name
    out = from_r("glm(y ~ x, data = d, weights = as.numeric(w), family = binomial())")
    assert out["untranslated_arguments"] == ["weights"]
    assert "weights" not in out["arguments"]
    assert "weights" not in out["python_code"]
    out = from_r("glm(y ~ x, data = d, family = poisson, offset = log(n))")
    assert out["complete"] and out["arguments"]["exposure"] == "n"
    out = from_r("glm(y ~ x, data = d, family = poisson, offset = log(n) + z)")
    assert not out["ok"] and "offset" in out["error"]


def test_r_matchit_left_hand_side_is_the_treatment():
    out = from_r("matchit(t ~ z + w, data = d, ratio = 2, caliper = 0.2)")
    args = out["arguments"]
    assert "y" not in args and out["missing_arguments"] == ["y"]
    assert args["treat"] == "t" and args["covariates"] == ["z", "w"]
    # MatchIt's defaults, written out because sp.match's differ
    assert args["replace"] is False and args["estimand"] == "ATT"
    assert args["n_matches"] == 2
    # MatchIt's caliper is in standard deviations of the distance by default
    assert args["caliper"] == 0.2 and args["caliper_scale"] == "sd"
    assert "untranslated_arguments" not in out
    assert "y=" not in out["python_code"]


def test_r_translation_code_is_the_arguments():
    """The emitted call carries every argument, and nothing else."""
    for line in (
        "lm(y ~ x, data = d, weights = w)",
        "glm(y ~ x, data = d, weights = w, family = binomial())",
        'glm(y ~ x, data = d, family = binomial(link = "cloglog"))',
        "matchit(t ~ z, data = d, replace = TRUE)",
    ):
        out = from_r(line)
        for key, value in out["arguments"].items():
            if key == "formula":
                assert repr(value) in out["python_code"]
            else:
                assert f"{key}={value!r}" in out["python_code"], (line, key)


def test_r_unread_arguments_are_reported_for_every_handler():
    """A handler that never looks at an argument cannot have translated it."""
    cases = {
        "feols(y ~ x | id, data = d, subset = ~z > 0)": ["subset"],
        'plm(y ~ x, data = d, index = c("id","t"), subset = z > 0)': ["subset"],
        "lmer(y ~ x + (1 | g), data = d, weights = w)": ["weights"],
        "glmer(y ~ x + (1|g), data = d, family = binomial, offset = o)": ["offset"],
        "felm(y ~ x | id | 0 | id, data = d, weights = 1 / d$w)": ["weights"],
    }
    for line, expected in cases.items():
        out = from_r(line)
        assert out["ok"], line
        assert out["untranslated_arguments"] == expected, line
        assert all(any(k in n for n in out["notes"]) for k in expected), line
    # nothing to report on a call that is fully carried over
    assert "untranslated_arguments" not in from_r("feols(y ~ x | id, data = df)")


def test_r_feols_weights_formula_and_lmer_ml():
    out = from_r("feols(y ~ x | id, data = d, weights = ~w)")
    assert out["python_code"] == "sp.feols('y ~ x | id', data=df, weights='w')"
    out = from_r("lmer(y ~ x + (1 | g), data = d, REML = FALSE)")
    assert out["arguments"]["method"] == "ml"
    assert out["python_code"].endswith("method='ml')")


def test_r_att_gt_carries_what_changes_the_estimate():
    base = 'att_gt(yname="y", gname="g", tname="t", idname="i", data=d'
    out = from_r(base + ")")
    # R's default base period, which is not StatsPAI's
    assert out["arguments"]["base_period"] == "varying"
    assert "base_period='varying'" in out["python_code"]
    assert any("base_period" in n for n in out["notes"])
    out = from_r(
        base + ', control_group="notyettreated", xformla=~x1+x2, '
        'anticipation=1, base_period="universal", weightsname="w", bstrap=FALSE)'
    )
    a = out["arguments"]
    assert a["control_group"] == "notyettreated" and a["x"] == ["x1", "x2"]
    assert a["anticipation"] == 1 and a["base_period"] == "universal"
    assert a["weights"] == "w"
    assert out["untranslated_arguments"] == ["bstrap"]
    for key, value in a.items():
        assert f"{key}={value!r}" in out["python_code"]
    assert from_r(base + ", xformla=~log(x))")["ok"] is False
    assert from_r(base + ', control_group="never")')["ok"] is False


def test_r_a_frame_that_chooses_rows_is_reported():
    """``data = subset(df, ...)`` fits other rows than ``df``."""
    for line in (
        "lm(y ~ x, data = subset(df, g == 1))",
        "lm(y ~ x, data = df[df$g == 1, ])",
        "lm(y ~ x, df[df$g == 1, ])",
        "feols(y ~ x | id, dplyr::filter(df, g == 1), cluster = ~id)",
        "glm(y ~ x, family = binomial, data = df %>% filter(g == 1))",
    ):
        out = from_r(line)
        assert out["dropped"] == ["data"] and not out["complete"], line
        assert any("df.eval('g == 1'" in n for n in out["notes"]), line
    out = from_r("lm(y ~ x, data = na.omit(df))")
    assert out["dropped"] == ["data"] and "dropna" in out["notes"][-1]
    for line in ("lm(y ~ x, data = dat)", "lm(y ~ x, data = as.data.frame(dat))"):
        assert from_r(line)["complete"], line


def test_r_the_fit_inside_another_call():
    want = from_r("feols(y ~ x | id, data = df, cluster = ~id)")["python_code"]
    for line in (
        "summary(feols(y ~ x | id, data = df), cluster = ~id)",
        "df %>% feols(y ~ x | id, data = ., cluster = ~id)",
        "df |> feols(y ~ x | id, data = _, cluster = ~id)",
    ):
        assert from_r(line)["python_code"] == want, line
    out = from_r('coeftest(lm(y ~ x, df), vcov = vcovHC(lm(y ~ x, df), type = "HC1"))')
    assert out["python_code"] == "sp.vcov(sp.regress('y ~ x', data=df), 'hc1')"
    out = from_r(
        "coeftest(lm(y ~ x, df, subset = g == 1), vcov = vcovCL(m, cluster = ~g))"
    )
    assert out["dropped"] == ["subset"] and not out["complete"]


def test_r_exact_matching_is_refused():
    """It was sent to matching on propensity-score strata."""
    out = from_r('matchit(d ~ x1 + x2, data = df, method = "exact")')
    assert not out["ok"] and "stratify" in out["error"]
