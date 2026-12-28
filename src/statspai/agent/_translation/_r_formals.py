"""Argument order of the translated R functions, as ``names(formals(f))`` prints it.

R matches an unnamed argument by position: the ``0.25`` of
``rq(y ~ x, 0.25, df)`` is ``tau``. What follows ``...`` must be named. Written by
``tests/reference_parity/_fixtures/_generate_r_formals.R``;
``test_r_calls_parity.py`` compares the table with the file of that script.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

__all__ = ["FORMALS", "name_positionals"]

_TABLE = {
    "bptest": "formula varformula studentize data weights",
    "bgtest": "formula order order.by type data fill",
    "dwtest": "formula order.by alternative iterations exact tol data",
    "resettest": "formula power type data vcov",
    "vif": "mod",
    "lrtest": "object",
    "phtest": "x",
    "TukeyHSD": "x which ordered conf.level",
    "pairwise.t.test": "x g p.adjust.method pool.sd paired alternative",
    "p.adjust": "p method n",
    "survfit": (
        "formula data weights subset na.action stype ctype id cluster robust istate "
        "timefix etype model error entry time0"
    ),
    "survdiff": "formula data subset na.action rho timefix",
    "ks.test": "x y",
    "nls": (
        "formula data start control algorithm trace subset weights na.action model "
        "lower upper"
    ),
    "rma": (
        "yi vi sei weights ai bi ci di n1i n2i x1i x2i t1i t2i m1i m2i sd1i sd2i xi "
        "mi ri ti fi pi sdi r2i ni mods scale measure data slab subset add to drop00 "
        "intercept method weighted test level btt att tau2 verbose digits control"
    ),
    "loess": (
        "formula data weights subset na.action model span enp.target degree "
        "parametric drop.square normalize family method control"
    ),
    "sensemakr": (
        "model treatment benchmark_covariates kd ky q alpha r2dz.x r2yz.dx "
        "bound_label reduce"
    ),
    "glmnet": (
        "x y family weights offset alpha nlambda lambda.min.ratio lambda standardize "
        "intercept thresh dfmax pmax exclude penalty.factor lower.limits upper.limits "
        "maxit type.gaussian type.logistic standardize.response type.multinomial "
        "relax trace.it"
    ),
    "cv.glmnet": (
        "x y weights offset lambda type.measure nfolds foldid alignment grouped keep "
        "parallel gamma relax trace.it"
    ),
    "Anova": "mod error type white.adjust vcov. singular.ok",
    "anova": "object",
    "aov": "formula data projections qr contrasts",
    "fisher.test": (
        "x y workspace hybrid hybridPars control or alternative conf.int conf.level "
        "simulate.p.value B"
    ),
    "aggte": (
        "MP type balance_e min_e max_e na.rm bstrap biters cband alp clustervars"
    ),
    "att_gt": (
        "yname tname idname gname xformla data panel allow_unbalanced_panel "
        "control_group anticipation weightsname fix_weights alp bstrap cband "
        "biters clustervars est_method base_period faster_mode print_details pl "
        "cores compute_inffunc"
    ),
    "bacon": "formula data id_var time_var quietly",
    "betareg": (
        "formula data subset na.action weights offset link link.phi type dist nu "
        "control model y x"
    ),
    "binom.test": "x n p alternative conf.level",
    "censReg": "formula left right data subset start nGHQ logLikOnly",
    "clogit": "formula data weights subset na.action method",
    "coeftest": "x vcov. df",
    "cor.test": "x y alternative method exact conf.level continuity",
    "coxph": (
        "formula data weights subset na.action init control ties singular.ok "
        "robust model x y tt method id cluster istate statedata nocenter"
    ),
    "did_imputation": (
        "data yname gname tname idname first_stage wname wtr horizon pretrends "
        "cluster_var"
    ),
    "did_multiplegt_dyn": (
        "df outcome group time treatment effects design normalized "
        "normalized_weights effects_equal placebo controls trends_nonparam "
        "trends_lin continuous weight cluster by by_path predict_het "
        "predict_het_hc2bm date_first_switch same_switchers same_switchers_pl "
        "switchers only_never_switchers ci_level graph_off save_results "
        "save_sample less_conservative_se more_granular_demeaning bootstrap "
        "dont_drop_larger_lower drop_if_d_miss_before_first_switch ggplot_args"
    ),
    "did2s": (
        "data yname first_stage second_stage treatment cluster_var weights "
        "bootstrap n_bootstraps return_bootstrap verbose"
    ),
    "didFF": (
        "data yname tname idname gname weightsname est_method xformla panel "
        "allow_unbalanced_panel nevertreated control_group anticipation nbins "
        "binpoints numSims seed lb_graph ub_graph aggte_type balance_e min_e "
        "max_e distDD pl cores"
    ),
    "drdid": (
        "yname tname idname dname xformla data panel estMethod weightsname boot "
        "boot.type nboot inffunc trim.level"
    ),
    "emfx": "object type by_xvar compress collapse predict post_only window lean",
    "etwfe": "fml tvar gvar data ivar xvar tref gref cgroup fe family",
    "feglm": (
        "fml data family vcov offset weights subset split fsplit split.keep "
        "split.drop cluster se ssc panel.id panel.time.step "
        "panel.duplicate.method start etastart mustart fixef fixef.rm fixef.tol "
        "fixef.iter fixef.algo collin.tol glm.iter glm.tol nthreads lean warn "
        "notes verbose only.coef data.save fixef.keep_names mem.clean only.env "
        "env"
    ),
    "felm": "formula data exactDOF subset na.action contrasts weights",
    "feols": (
        "fml data vcov weights offset subset split fsplit split.keep split.drop "
        "cluster se ssc panel.id panel.time.step panel.duplicate.method fixef "
        "fixef.rm fixef.tol fixef.iter fixef.algo collin.tol nthreads lean "
        "verbose warn notes only.coef data.save fixef.keep_names demeaned "
        "mem.clean only.env env"
    ),
    "fepois": (
        "fml data vcov offset weights subset split fsplit split.keep split.drop "
        "cluster se ssc panel.id panel.time.step panel.duplicate.method start "
        "etastart mustart fixef fixef.rm fixef.tol fixef.iter fixef.algo "
        "collin.tol glm.iter glm.tol nthreads lean warn notes verbose "
        "fixef.keep_names mem.clean only.env only.coef data.save env"
    ),
    "geeglm": (
        "formula family data weights subset na.action start etastart mustart "
        "offset control method contrasts id waves zcor corstr scale.fix "
        "scale.value std.err"
    ),
    "glm": (
        "formula family data weights subset na.action start etastart mustart "
        "offset control model method x y singular.ok contrasts"
    ),
    "glm.nb": (
        "formula data weights subset na.action start etastart mustart control "
        "method model x y contrasts"
    ),
    "glmer": (
        "formula data family control start verbose nAGQ subset weights na.action "
        "offset contrasts mustart etastart devFunOnly"
    ),
    "gsynth": (
        "formula data Y D X na.rm index weight force cl r lambda nlambda CV "
        "criterion k EM estimator se nboots inference parallel cores tol seed "
        "min.T0 alpha normalize"
    ),
    "heckit": "selection outcome data method",
    "hurdle": (
        "formula data subset na.action weights offset dist zero.dist link control "
        "model y x"
    ),
    "iv_robust": (
        "formula data weights subset clusters fixed_effects se_type ci alpha "
        "diagnostics return_vcov try_cholesky"
    ),
    "ivreg": (
        "formula instruments data subset na.action weights offset contrasts model "
        "y x"
    ),
    "kruskal.test": "x g",
    "linearHypothesis": "model",
    "lm": (
        "formula data subset weights na.action method model x y qr singular.ok "
        "contrasts offset"
    ),
    "lm_robust": (
        "formula data weights subset clusters fixed_effects se_type ci alpha "
        "return_vcov try_cholesky"
    ),
    "lmer": (
        "formula data REML control start verbose subset weights na.action offset "
        "contrasts devFunOnly"
    ),
    "lmrob": (
        "formula data subset weights na.action method model x y singular.ok "
        "contrasts offset control init"
    ),
    "matchit": (
        "formula data method distance link distance.options estimand exact "
        "mahvars antiexact discard reestimate s.weights replace m.order caliper "
        "std.caliper ratio verbose include.obj normalize"
    ),
    "modelsummary": (
        "models output fmt estimate statistic vcov conf_level exponentiate stars "
        "shape coef_map coef_omit coef_rename gof_map gof_omit gof_function "
        "group_map add_columns add_rows align notes title escape"
    ),
    "multinom": (
        "formula data weights subset na.action contrasts Hess summ censored model"
    ),
    "oneway.test": "formula data subset na.action var.equal",
    "plm": (
        "formula data subset weights na.action effect model random.method "
        "random.models random.dfcor inst.method restrict.matrix restrict.rhs "
        "index"
    ),
    "pmg": "formula data subset na.action model index trend",
    "polr": "formula data weights start",
    "prop.test": "x n p alternative conf.level correct",
    "pwr.t.test": "n d sig.level power type alternative",
    "rdbwselect": (
        "y x c fuzzy deriv p q covs covs_drop ginv.tol kernel weights bwselect "
        "vce cluster nnmatch scaleregul sharpbw all subset masspoints bwcheck "
        "bwrestrict stdvars data"
    ),
    "rddensity": (
        "X c p q fitselect kernel vce massPoints h bwselect all regularize "
        "nLocalMin nUniqueMin bino binoW binoN binoWStep binoNStep binoNW binoP"
    ),
    "rdrobust": (
        "y x c fuzzy deriv p q h b rho covs covs_drop ginv.tol kernel weights "
        "bwselect vce cluster nnmatch level scalepar scaleregul sharpbw subset "
        "masspoints bwcheck bwrestrict stdvars data"
    ),
    "rlm": "formula data weights",
    "rq": "formula tau data subset weights na.action method model contrasts",
    "selection": (
        "selection outcome data weights subset method type start boundaries ys xs "
        "yo xo mfs mfo printLevel print.level"
    ),
    "shapiro.test": "x",
    "staggered": (
        "df i t g y estimand A_theta_list A_0_list eventTime beta use_DiD_A0 "
        "return_full_vcv use_last_treated_only compute_fisher "
        "num_fisher_permutations skip_data_check"
    ),
    "staggered_cs": (
        "df i t g y estimand A_theta_list A_0_list eventTime return_full_vcv "
        "compute_fisher num_fisher_permutations skip_data_check"
    ),
    "staggered_sa": (
        "df i t g y estimand A_theta_list A_0_list eventTime return_full_vcv "
        "compute_fisher num_fisher_permutations skip_data_check"
    ),
    "survreg": (
        "formula data weights subset na.action dist init scale control parms "
        "model x y robust cluster score"
    ),
    "svydesign": ("ids probs strata variables fpc data nest check.strata weights pps"),
    "svyglm": "formula design subset family start",
    "synth": (
        "data.prep.obj X1 X0 Z0 Z1 custom.v optimxmethod genoud quadopt "
        "Margin.ipop Sigf.ipop Bound.ipop verbose"
    ),
    "t.test": "x y alternative mu paired var.equal conf.level",
    "tobit": "formula left right dist subset data",
    "truncreg": (
        "formula data subset weights na.action point direction model y x scaled"
    ),
    "var.test": "x y ratio alternative conf.level",
    "weightit": (
        "formula data method estimand stabilize focal by s.weights ps missing "
        "verbose include.obj keep.mparts"
    ),
    "wilcox.test": (
        "x y alternative mu paired exact correct conf.int conf.level tol.root "
        "digits.rank"
    ),
    "zeroinfl": (
        "formula data subset na.action weights offset dist link control model y x"
    ),
}

FORMALS: Dict[str, Tuple[str, ...]] = {
    fn: tuple(names.split()) for fn, names in _TABLE.items()
}

#: the data frame, which every translation calls ``df``
DATA_NAMES = frozenset({"data", "df"})


def name_positionals(fn: str, pos: List[str], kw: Dict[str, str]) -> List[str]:
    """The name R gives to each unnamed argument; ``""`` when it has none."""
    free = [name for name in FORMALS.get(fn, ()) if name not in kw]
    return [free[i] if i < len(free) else "" for i in range(len(pos))]
