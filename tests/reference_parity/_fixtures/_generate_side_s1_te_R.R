#!/usr/bin/env Rscript
# Second-side references in R for treatment-effect tools:
#   sp.dose_response      causaldrf::hi_est (normal GPS)
#   sp.gformula_survival  glm on person-months, standardised by hand
#   sp.manski_bounds, sp.horowitz_manski   experiment::ATEbounds
#   sp.multi_treatment    PSweight::PSweight(augmentation = TRUE), 3 arms
#   sp.rotemberg_summary  bartik.weight::bw
#   sp.survivor_average_causal_effect  basic_lee_bound() of
#       github.com/vsemenova/leebounds (functions, not a package)
#   sp.pscore             glm
#   sp.dist_iv            lm / glm / quantreg::rq on Abadie's weights
#   sp.iv_mediate         ivreg::ivreg equation by equation
#   sp.zero_first_stage   fixest::feols
#   Rscript tests/reference_parity/_fixtures/_generate_side_s1_te_R.R
suppressMessages({
  library(jsonlite); library(causaldrf); library(experiment); library(PSweight)
  library(bartik.weight); library(quantreg); library(ivreg); library(fixest)
  library(sandwich)
})
here <- "tests/reference_parity/_fixtures"
rd <- function(f) read.csv(file.path(here, f))
v <- function(p) as.character(packageVersion(p))
u <- function(x) unname(as.numeric(x))
pk <- c("causaldrf", "experiment", "PSweight", "bartik.weight", "quantreg", "ivreg",
  "fixest", "sandwich")
lee_sha <- "8c7959547e02efff5b65026f97026db97fe80ba6"
out <- list(`_meta` = c(list(R = R.version.string, leebounds = lee_sha),
  setNames(lapply(pk, v), pk)))
tight <- glm.control(epsilon = 1e-15, maxit = 100)

# --- dose response ------------------------------------------------------------
cs <- rd("teffects_cs.csv")
doses <- c(0, .5, 1, 1.5, 2)
h <- hi_est(Y = ydose, treat = tc, treat_formula = tc ~ x1 + x2,
  outcome_formula = ydose ~ tc + I(tc^2) + gps + I(gps^2) + tc * gps,
  data = cs, grid_val = doses, treat_mod = "Normal")
out$hi_est <- u(h$param)
out$hi_est_coef <- u(coef(h$out_mod))

# --- worst-case bounds: each unit appears once per arm with the outcome it
# --- does not have set to missing
for (y in c("yb", "ydose")) {
  dd <- rbind(data.frame(arm = 1, y = ifelse(cs$d == 1, cs[[y]], NA)),
    data.frame(arm = 0, y = ifelse(cs$d == 0, cs[[y]], NA)))
  dd$arm <- factor(dd$arm)
  b <- ATEbounds(y ~ arm, data = dd, maxY = max(cs[[y]]), minY = min(cs[[y]]))
  out[[paste0("atebounds_", y)]] <- list(bounds = u(b$bounds),
    names = colnames(b$bounds), rows = rownames(b$bounds),
    bounds_y = u(t(b$bounds.Y)), y_rows = rownames(b$bounds.Y),
    lim = c(min(cs[[y]]), max(cs[[y]])))
}

# --- three-arm augmented weighting ---------------------------------------------
# PSweight fits the three-arm score by nnet::multinom at its default reltol
# whatever ps.control says; that leaves 1.3e-6 in the SEs. The wrapper changes the stopping rule and nothing else.
fit3 <- nnet::multinom
assignInNamespace("multinom", function(...) {
  do.call(fit3, modifyList(list(...), list(reltol = 0, abstol = 0, maxit = 5000)))
}, "nnet")
cs$t3 <- as.character(cs$t3)
ps <- PSweight(ps.formula = t3 ~ x1 + x2, yname = "ymt", data = cs, weight = "IPW",
  augmentation = TRUE, out.formula = ymt ~ x1 + x2, family = "gaussian")
assignInNamespace("multinom", fit3, "nnet")
out$psw_mu <- u(ps$muhat)
out$psw_V <- unname(ps$covmu)

# --- Lee / survivor bounds --------------------------------------------------------
f <- file.path(here, "_ado_side_s1", "leebounds.R")
if (!file.exists(f)) download.file(paste0("https://raw.githubusercontent.com/vsemenova/",
  "leebounds/", lee_sha, "/R/leebounds.R"), f, quiet = TRUE, method = "curl")
source(f)
lee <- data.frame(treat = cs$d, selection = cs$s, outcome = ifelse(cs$s == 1, cs$ys, 0),
  weights = 1)
out$lee <- lapply(basic_lee_bound(lee), u)

# --- propensity score ----------------------------------------------------------------
ll <- rd("matching_lalonde.csv")
fm <- treat ~ age + educ + married + nodegree + re74 + re75 + black + hispan
out$ps_logit <- u(fitted(glm(fm, binomial, ll, control = tight)))
out$ps_probit <- u(fitted(glm(fm, binomial("probit"), ll, control = tight)))

# --- complier quantile regression --------------------------------------------------
iv <- rd("ivqte_weights.csv")
p <- fitted(glm(z ~ x + b, binomial, iv, control = tight))
k <- with(iv, 1 - d * (1 - z)/(1 - p) - (1 - d) * z/p)
kp <- numeric(nrow(iv))
for (a in 0:1) kp[iv$d == a] <- fitted(lm(k ~ y + x + b, cbind(iv, k = k), iv$d == a))
kp <- pmax(kp, 0)
for (q in c(.25, .5, .75)) out[[paste0("aai_", 100 * q)]] <-
  u(coef(rq(y ~ d + x + b, tau = q, data = iv, weights = kp, subset = kp > 0)))
out$aai_share <- mean(k)
# marginal complier distributions, running maximum, smallest outcome that reaches q
w <- with(iv, (z - p)/(p * (1 - p)))
o <- order(iv$y)
qs <- c(.1, .25, .5, .75, .9)
qf <- function(num) { F <- cummax(cumsum(num[o])/sum(num)); iv$y[o][sapply(qs, function(q) which(F >= q)[1])] }
out$lqte <- qf(w * iv$d) - qf(-w * (1 - iv$d))
out$lqte_share <- mean(w * iv$d)

# --- mediation with one instrument --------------------------------------------------
md <- rd("iv_mediate.csv")
eq <- function(cov, vc) {
  z <- paste(c("", cov), collapse = " + ")
  f1 <- ivreg(as.formula(paste0("m ~ t", z, " | z", z)), data = md)        # T -> M
  f2 <- ivreg(as.formula(paste0("y ~ m + t", z, " | z + t", z)), data = md) # M, T -> Y
  f3 <- ivreg(as.formula(paste0("y ~ t", z, " | z", z)), data = md)        # total
  V <- function(m) switch(vc, plain = vcov(m), robust = vcovHC(m, type = "HC1"),
    cluster = vcovCL(m, md$cl, type = "HC1"))
  g <- function(m, t) c(coef(m)[[t]], sqrt(V(m)[t, t]))
  list(t_m = g(f1, "t"), m_y = g(f2, "m"), t_y = g(f2, "t"), total = g(f3, "t"))
}
out$ivm_plain <- eq(NULL, "plain")
out$ivm_cov <- eq(c("w1", "w2"), "plain")
out$ivm_cov_robust <- eq(c("w1", "w2"), "robust")
out$ivm_cov_cluster <- eq(c("w1", "w2"), "cluster")

# --- zero-first-stage correction -----------------------------------------------------
zf <- rd("zero_first_stage.csv")
one <- function(vc, fe) {
  s <- if (fe) " | f" else ""
  a <- subset(zf, zfs == 1); b <- subset(zf, zfs == 0)
  g <- function(m, k) { ct <- coeftable(m); c(ct[k, 1], ct[k, 2]) }
  e <- function(l, dta) feols(as.formula(paste0(l, " ~ z + x", s)), dta, vcov = vc, fixef.tol = 1e-11)
  iv <- feols(as.formula(paste0("y ~ x", if (fe) " | f" else "", " | d ~ z")), b, vcov = vc, fixef.tol = 1e-11)
  list(pi_zfs = g(e("d", a), "z"), gamma = g(e("y", a), "z"), pi_main = g(e("d", b), "z"),
    rho = g(e("y", b), "z"), iv = g(iv, "fit_d"))
}
out$zfs_robust <- one("hetero", FALSE)
out$zfs_cluster <- one(~g, FALSE)
out$zfs_absorb <- one(~g, TRUE)

# --- Rotemberg weights ---------------------------------------------------------------
pn <- rd("rotemberg_panel.csv"); sh <- rd("rotemberg_shocks.csv")
Z <- grep("^sh", names(pn), value = TRUE)
# shares by period: one column per industry and year, zero outside the year
loc <- data.frame(row.names = seq_len(nrow(pn))); glb <- NULL
for (yr in sort(unique(pn$year))) for (z in Z) {
  nm <- paste0(z, "_", yr)
  loc[[nm]] <- ifelse(pn$year == yr, pn[[z]], 0)
  g <- sh$g[sh$year == yr & paste0("sh", sh$ind) == z]
  glb <- rbind(glb, data.frame(ind = z, year = yr, g = if (length(g)) g else 0))
}
r <- bw(pn, "y", "x", c("c1", "c2", "t2"), "w", loc, names(loc), glb, "g")
out$bw <- list(ind = r$ind, year = r$year, g = r$g, alpha = r$alpha, beta = r$beta)

# --- pooled logistic standardisation ----------------------------------------------------
nh <- rd("gformula_survival_data.csv")
nh$dur <- ifelse(nh$death == 1, (nh$yrdth - 83) * 12 + nh$modth, 120)
pt <- nh[rep(seq_len(nrow(nh)), nh$dur), ]
pt$time <- sequence(nh$dur) - 1
pt$ev <- as.integer(pt$time == pt$dur - 1 & pt$death == 1)
X <- paste("sex + race + age + I(age^2) + factor(education) + smokeintensity +",
  "I(smokeintensity^2) + smokeyrs + I(smokeyrs^2) + factor(exercise) + factor(active) +",
  "wt71 + I(wt71^2)")
hz <- "ev ~ qsmk + I(qsmk*time) + I(qsmk*time^2) + time + I(time^2)"
curve <- function(fm) {
  m <- glm(as.formula(fm), binomial, pt, control = tight)
  sapply(0:1, function(a) {
    S <- rep(1, nrow(nh)); r <- numeric(120)
    for (t in 0:119) { d <- nh; d$qsmk <- a; d$time <- t
      S <- S * (1 - predict(m, d, type = "response")); r[t + 1] <- mean(S) }
    r[c(24, 60, 120)] })
}
c1 <- curve(hz); c2 <- curve(paste(hz, "+", X))
out$gf_plain <- list(S0 = c1[, 1], S1 = c1[, 2])
out$gf_std <- list(S0 = c2[, 1], S1 = c2[, 2])
out$gf_n <- nrow(pt)
write_json(out, file.path(here, "side_s1_te_R.json"), digits = I(17),
  auto_unbox = TRUE, pretty = TRUE)
