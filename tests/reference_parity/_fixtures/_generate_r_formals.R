# The argument names, in order, of every R function sp.from_r translates: R
# matches unnamed arguments by position. Run from this directory:
#   Rscript _generate_r_formals.R
where <- list(
  did = c("aggte", "att_gt"), betareg = "betareg", stats = c("aov", "binom.test",
  "fisher.test", "glm", "lm", "prop.test", "oneway.test", "loess", "nls",
  "p.adjust", "pairwise.t.test"), censReg = "censReg", survival = c("clogit",
  "coxph", "survdiff", "survreg"), lmtest = c("bgtest", "bptest", "coeftest",
  "dwtest", "resettest"), glmnet = c("cv.glmnet", "glmnet"), metafor = "rma", didFF = "didFF", etwfe = c("emfx",
  "etwfe"), fixest = c("feglm", "feols", "fepois"), lfe = "felm", geepack = "geeglm",
  MASS = c("glm.nb"), lme4 = c("glmer", "lmer"), sampleSelection = c("heckit",
  "selection"), pscl = c("hurdle", "zeroinfl"), estimatr = c("iv_robust",
  "lm_robust"), AER = c("ivreg", "tobit"), car = "linearHypothesis", robustbase =
  "lmrob", MatchIt = "matchit", nnet = "multinom", plm = c("plm", "pmg"), pwr =
  "pwr.t.test", rdrobust = c("rdrobust", "rdbwselect"), quantreg = "rq", staggered =
  c("staggered", "staggered_cs", "staggered_sa"), survey = c("svydesign", "svyglm"),
  Synth = "synth", truncreg = "truncreg", WeightIt = "weightit", did2s = "did2s",
  didimputation = "did_imputation", gsynth = "gsynth", rddensity = "rddensity",
  DRDID = "drdid", bacondecomp = "bacon", DIDmultiplegtDYN = "did_multiplegt_dyn",
  modelsummary = "modelsummary")
# S3 generics: the method for a formula or a numeric vector
method <- list(MASS = c(polr = "polr", rlm = "rlm.formula"),
  stats = c(t.test = "t.test.default", wilcox.test = "wilcox.test.default",
    cor.test = "cor.test.default", var.test = "var.test.default",
    kruskal.test = "kruskal.test.default", shapiro.test = "shapiro.test",
    anova = "anova.lm", ks.test = "ks.test.default", TukeyHSD = "TukeyHSD.aov"),
  car = c(Anova = "Anova.lm", vif = "vif.default"), lmtest = c(lrtest =
    "lrtest.default"), plm = c(phtest = "phtest"), sensemakr =
    c(sensemakr = "sensemakr.lm"), survival = c(survfit = "survfit.formula"))
rows <- data.frame(fn = character(), formals = character())
add <- function(fn, f) rows[nrow(rows) + 1, ] <<-
  list(fn, paste(names(formals(f)), collapse = " "))
for (p in names(where)) for (fn in where[[p]]) {
  f <- tryCatch(getExportedValue(p, fn), error = function(e) NULL)
  if (is.null(f)) { cat("not installed:", p, fn, "\n"); next }
  add(fn, f)
}
for (p in names(method)) for (fn in names(method[[p]]))
  add(fn, getFromNamespace(method[[p]][[fn]], p))
rows <- rows[order(rows$fn), ]
write.csv(rows, "r_formals.csv", row.names = FALSE, quote = FALSE)
