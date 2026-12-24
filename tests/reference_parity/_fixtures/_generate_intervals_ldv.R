# ---------------------------------------------------------------------------
# R p-values and confidence limits for the likelihood family
# (tests/reference_parity/test_intervals_ldv_parity.py).
#
# R 4.5: glm + sandwich + lmtest, censReg, AER, sampleSelection, quantreg,
# betareg, fixest, MASS. Run from this directory:
#   Rscript _generate_intervals_ldv.R
# Reads ml_sandwich_data.csv, vce_grammar_data.csv, glm_gamma_dispersion.csv,
# ldv_design_data.csv, betareg_information.csv,
# ../../stata_translation_holdout/holdout_cross.csv.
# Writes intervals_ldv_R.csv.
# ---------------------------------------------------------------------------
suppressPackageStartupMessages({
  library(sandwich); library(lmtest); library(censReg); library(AER)
  library(sampleSelection); library(quantreg); library(betareg); library(fixest)
})
setFixest_nthreads(1)
source("_intervals_dump.R")
ctl <- glm.control(epsilon = 1e-14, maxit = 200)

# lmtest prints a table and its limits with one distribution: the normal for
# a glm unless df is given.
from_lmtest <- function(spec, m, V = NULL, df = NULL) {
  ct <- if (is.null(df)) coeftest(m, vcov. = V) else coeftest(m, vcov. = V, df = df)
  ci <- function(l) if (is.null(df)) coefci(m, level = l, vcov. = V) else
    coefci(m, level = l, vcov. = V, df = df)
  iv_wald(spec, setNames(ct[, 1], rownames(ct)), ct[, 2], ct[, 4],
          ci(0.95), ci(0.90), if (is.null(df)) NA else df)
}

d <- read.csv("ml_sandwich_data.csv")
fits <- list(logit = list(yb ~ x1 + x2, binomial()),
             poisson = list(c ~ x1 + x2, poisson()),
             probit = list(yb ~ x1 + x2, binomial("probit")))
for (nm in names(fits)) for (wt in c("none", "w")) {
  d$.w <- if (wt == "none") 1 else d$w
  m <- suppressWarnings(glm(fits[[nm]][[1]], family = fits[[nm]][[2]], data = d,
                            weights = .w, control = ctl))
  from_lmtest(paste(nm, wt, "classical", sep = "_"), m)
  for (type in c("HC0", "HC1", "HC2", "HC3"))
    from_lmtest(paste(nm, wt, tolower(type), sep = "_"), m, vcovHC(m, type = type))
}
m <- glm(c ~ x1 + x2 + offset(log(expo)), family = poisson, data = d, control = ctl)
from_lmtest("poisson_exposure_classical", m)
from_lmtest("poisson_exposure_hc0", m, vcovHC(m, type = "HC0"))

# Families with an estimated dispersion: summary.glm refers them to t(N - K)
from_summary_glm <- function(spec, m) {
  s <- coef(summary(m))
  stopifnot(colnames(s)[4] == "Pr(>|t|)")
  k <- m$df.residual
  iv_wald(spec, setNames(s[, 1], rownames(s)), s[, 2], s[, 4],
          coefci(m, level = 0.95, df = k), coefci(m, level = 0.90, df = k), k)
}
v <- read.csv("vce_grammar_data.csv")
from_summary_glm("glm_gaussian_identity", glm(yl ~ x1 + x2, data = v, control = ctl))
g <- read.csv("glm_gamma_dispersion.csv")
from_summary_glm("glm_gamma_log", glm(y ~ x1 + x2, Gamma("log"), g, control = ctl))
from_summary_glm("glm_inverse_gaussian_log",
                 glm(y ~ x1 + x2, inverse.gaussian("log"), g, control = ctl))
m <- glm(yb ~ x1 + x2, binomial("cauchit"), v, control = ctl)
from_lmtest("glm_binomial_cauchit", m)

# Censored regression: both packages print normal tests
l <- read.csv("ldv_design_data.csv")
m <- censReg(y ~ x1 + x2, left = 0, data = l, method = "NR", tol = 1e-12,
             gradtol = 1e-10, reltol = 1e-14)
s <- coef(summary(m)); s <- s[rownames(s) != "logSigma", ]
iv_wald("tobit_censReg", setNames(s[, 1], rownames(s)), s[, 2], s[, 4],
        confint(m, level = 0.95)[rownames(s), ], confint(m, level = 0.90)[rownames(s), ])
m <- AER::tobit(y ~ x1 + x2, left = 0, data = l,
                control = survival::survreg.control(rel.tolerance = 1e-14, maxiter = 200))
s <- summary(m)$coefficients; s <- s[rownames(s) != "Log(scale)", ]
iv_wald("tobit_AER", setNames(s[, 1], rownames(s)), s[, 2], s[, 4],
        confint(m, level = 0.95)[rownames(s), ], confint(m, level = 0.90)[rownames(s), ])

# Heckman two-step: sampleSelection prints t(N - number of parameters)
m <- heckit(s ~ x1 + x2 + z3, yh ~ x1 + x2, data = l)
s <- summary(m); e <- s$estimate
keep <- !is.na(e[, 2])
rn <- rownames(e); np <- 4
rn <- paste0(c(rep("s:", np), rep("yh:", 3), rep("", nrow(e) - np - 3)), rn)
iv_wald("heckit", setNames(e[keep, 1], rn[keep]), e[keep, 2], e[keep, 4],
        df = s$param$df)

# Heckman ML: the same t rule
m <- selection(s ~ x1 + x2 + z3, yh ~ x1 + x2, data = l, method = "ml",
               maxMethod = "NR", tol = 1e-12, gradtol = 1e-10, reltol = 1e-14)
s <- summary(m); e <- s$estimate
rn <- paste0(c(rep("s:", np), rep("yh:", 3), rep("", nrow(e) - np - 3)), rownames(e))
cat("selection ml df", s$param$df, "\n"); print(e)
iv_wald("selection_ml", setNames(e[1:7, 1], rn[1:7]), e[1:7, 2], e[1:7, 4],
        df = s$param$df)

# Quantile regression: t(N - K), no confint for se = "nid" / "ker"
for (se in c("nid", "ker", "iid")) for (wt in c("none", "w")) {
  l$.w <- if (wt == "none") 1 else l$w
  s <- summary(rq(yq ~ x1 + x2, tau = 0.5, data = l, weights = .w), se = se)
  cc <- s$coefficients
  iv_wald(paste("rq", se, wt, sep = "_"), setNames(cc[, 1], rownames(cc)),
          cc[, 2], cc[, 4], df = s$rdf)
}

# Beta regression, expected information (the package default)
b <- read.csv("betareg_information.csv")
cfg <- list(logit_z = list(y ~ x1 + x2 | z1, "logit"), probit = list(y ~ x1 + x2 | 1, "probit"),
            cloglog_z = list(y ~ x1 + x2 | z1, "cloglog"), loglog = list(y ~ x1 + x2 | 1, "loglog"))
for (nm in names(cfg)) {
  m <- betareg(cfg[[nm]][[1]], data = b, link = cfg[[nm]][[2]], link.phi = "log",
               control = betareg.control(fstol = 1e-12, reltol = 1e-14))
  s <- coef(summary(m)); s <- if (is.list(s)) do.call(rbind, s) else s
  iv_wald(paste0("betareg_", nm), setNames(s[, 1], names(coef(m))), s[, 2], s[, 4],
          confint(m, level = 0.95), confint(m, level = 0.90))
}

# Poisson with absorbed effects: fixest prints normal tests
h <- read.csv("../../stata_translation_holdout/holdout_cross.csv")
for (nm in c("hetero", "cluster", "iid", "twoway")) {
  V <- switch(nm, hetero = "hetero", cluster = ~g, iid = "iid", twoway = ~g + k)
  m <- summary(fepois(cnt ~ x1 + x2 | k, data = h, glm.tol = 1e-10, fixef.tol = 1e-10),
               vcov = V)
  ct <- coeftable(m)
  iv_wald(paste0("fepois_", nm), setNames(ct[, 1], rownames(ct)), ct[, 2], ct[, 4],
          confint(m, level = 0.95), confint(m, level = 0.90))
}
iv_write("intervals_ldv_R.csv")
