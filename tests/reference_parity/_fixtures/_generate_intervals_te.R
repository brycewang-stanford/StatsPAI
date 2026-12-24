# ---------------------------------------------------------------------------
# R p-values and confidence limits for the treatment-effect family
# (tests/reference_parity/test_intervals_te_parity.py): tmle, WeightIt,
# propensity, AIPW, Matching. R 4.5. Run from this directory:
#   Rscript _generate_intervals_te.R
# Reads tmle_design_data.csv, ebalance_*.csv, barrett_ps_workflow.csv,
# teffects_cs.csv, psm_options_data.csv. Writes intervals_te_R.csv.
# ---------------------------------------------------------------------------
suppressPackageStartupMessages({
  library(tmle); library(WeightIt); library(propensity); library(AIPW)
  library(SuperLearner); library(jsonlite)
})
source("_intervals_dump.R")

# tmle prints 95% limits only
dat <- read.csv("tmle_design_data.csv")
set.seed(1)
for (fam in c("gaussian", "binomial")) for (case in c("plain", "cluster", "weights", "weights_cluster")) {
  args <- list(Y = if (fam == "gaussian") dat$y else dat$yb, A = dat$d,
               W = dat[, c("x1", "x2", "x3")], family = fam, Q.SL.library = "SL.glm",
               g.SL.library = "SL.glm", gbound = 0.025, cvQinit = FALSE)
  if (grepl("cluster", case)) args$id <- dat$g
  if (grepl("weights", case)) args$obsWeights <- dat$w
  e <- do.call(tmle, args)$estimates$ATE
  iv_row(paste("tmle", fam, case, sep = "_"), "ATE", e$psi, sqrt(e$var.psi),
         e$pvalue, e$CI[1], e$CI[2])
}

# WeightIt::lm_weightit(vcov = "asympt"): entropy balancing
ref <- fromJSON("ebalance_weightit_R.json")
for (key in setdiff(names(ref), "_provenance")) {
  c0 <- ref[[key]]; df <- read.csv(c0$data)
  f <- as.formula(paste("d ~", paste(c0$covariates, collapse = " + ")))
  W <- weightit(f, data = df, method = "ebal", estimand = "ATT", moments = c0$moments)
  m <- lm_weightit(y ~ d, data = df, weightit = W, vcov = "asympt")
  s <- coef(summary(m))
  a <- confint(m, level = 0.95); b <- confint(m, level = 0.90)
  iv_row(paste0("ebalance_", key), "d", s["d", 1], s["d", 2], s["d", 4],
         a["d", 1], a["d", 2], b["d", 1], b["d", 2])
}

# propensity::ipw
d <- read.csv("barrett_ps_workflow.csv")
pm <- glm(t ~ x1 + x2 + b, data = d, family = binomial(),
          control = glm.control(epsilon = 1e-14, maxit = 100))
ps <- unname(fitted(pm))
wts <- list(ATE = wt_ate, ATT = wt_att, ATM = wt_atm, ATO = wt_ato)
for (est in names(wts)) {
  d$w <- as.numeric(wts[[est]](ps, d$t))
  om <- lm(y ~ t, data = d, weights = w)
  r <- lapply(c(0.95, 0.90), function(l)
    as.data.frame(ipw(pm, om, .data = d, estimand = tolower(est), conf_level = l)))
  iv_row(paste0("ipw_", est), "t", r[[1]]$estimate, r[[1]]$std.err, r[[1]]$p.value,
         r[[1]]$ci.lower, r[[1]]$ci.upper, r[[2]]$ci.lower, r[[2]]$ci.upper)
}

# AIPW prints 95% limits and no p-value
cs <- read.csv("teffects_cs.csv")
SL.glm.logit <- function(Y, X, newX, family, obsWeights, ...)
  SuperLearner::SL.glm(Y, X, newX, family = binomial(), obsWeights, ...)
a <- AIPW$new(Y = cs$y, A = cs$d, W = cs[, c("x1", "x2", "x3")], Q.SL.library = "SL.glm",
              g.SL.library = "SL.glm.logit", k_split = 1, verbose = FALSE)
suppressWarnings(a$stratified_fit()$summary(g.bound = 0.01))
rs <- a$result
r <- rs["Mean Difference", ]
iv_row("aipw_influence", "d", r[["Estimate"]], r[["SE"]], NA, r[["95% LCL"]], r[["95% UCL"]])

# Matching::Match: summary() prints a p-value (no limits), read as printed.
# The effect 1.5 is taken off the treated so that the p-value has digits.
d <- read.csv("psm_options_data.csv")
Z <- as.matrix(d[, c("x1", "x2", "x3", "x4")])
ps <- as.numeric(fitted(glm(d$d ~ Z, family = binomial)))
for (adj in c(FALSE, TRUE)) {
  m <- Matching::Match(Y = d$y - 1.5 * d$d, Tr = d$d, X = ps, estimand = "ATT",
                       M = 1, distance.tolerance = 1e-12, sample = TRUE,
                       Var.calc = 1, BiasAdjust = adj, Z = Z)
  out <- capture.output(summary(m, digits = 16))
  p <- as.numeric(sub("^p.val\\.+", "", grep("^p.val", out, value = TRUE)))
  iv_row(if (adj) "match_biasadj" else "match", "d", m$est[1], m$se[1], p)
}
iv_write("intervals_te_R.csv")
