# R references for test_scope_did2_options_parity.py: everyday options of
# sp.drdid, sp.ddd, sp.stacked_did, sp.bacon_decomposition, sp.rdbwselect,
# sp.gsynth, sp.augsynth and sp.metalearner that no committed fixture ran.
# Data: _generate_scope_did2_data.py, plus stacked_did_panel.csv,
# yuksel_aydede_gsynth.csv and synth_family_asc.csv.
# The meta-learner block is composed of lm / glm / vcovCL calls: no R package
# implements the five learners with user folds.
#
# Run from the repository root:
#   Rscript tests/reference_parity/_fixtures/_generate_scope_did2_R.R
suppressPackageStartupMessages({
  library(DRDID); library(triplediff); library(fixest); library(bacondecomp)
  library(rdrobust); library(sandwich); library(gsynth); library(augsynth)
  library(jsonlite)
})
setFixest_nthreads(1); setFixest_notes(FALSE)
here <- "tests/reference_parity/_fixtures"
rd_csv <- function(f) read.csv(file.path(here, f))
out <- list(meta = list(R = R.version.string, packages = sapply(
  c("DRDID", "triplediff", "fixest", "bacondecomp", "rdrobust", "sandwich",
    "gsynth", "fect", "augsynth"), function(p) as.character(packageVersion(p)))))

# --- DRDID, unit weights and no covariates ----------------------------------
d <- rd_csv("scope_did2_two_period.csv")
pre <- d[d$post == 0, ]; pos <- d[d$post == 1, ]
stopifnot(all(pre$id == pos$id))
for (cv in c("x", "none")) for (wt in c("w", "none")) {
  Xp <- if (cv == "x") cbind(1, pre$x1, pre$x2) else matrix(1, nrow(pre), 1)
  Xl <- if (cv == "x") cbind(1, d$x1, d$x2) else matrix(1, nrow(d), 1)
  wp <- if (wt == "w") pre$w else NULL
  wl <- if (wt == "w") d$w else NULL
  key <- paste("drdid", cv, wt, sep = "_")
  out[[key]] <- list()
  for (fn in c("drdid_panel", "drdid_imp_panel", "std_ipw_did_panel",
               "ipw_did_panel", "reg_did_panel", "twfe_did_panel")) {
    # twfe_did_panel adds its own intercept
    X <- if (fn == "twfe_did_panel") (if (cv == "x") Xp[, -1] else NULL) else Xp
    r <- do.call(fn, list(y1 = pos$y, y0 = pre$y, D = pre$treat, covariates = X,
                          i.weights = wp, boot = FALSE))
    out[[key]][[fn]] <- list(att = unname(r$ATT), se = unname(r$se), lci = unname(r$lci), uci = unname(r$uci))
  }
  for (fn in c("drdid_rc", "drdid_imp_rc", "drdid_rc1", "drdid_imp_rc1",
               "std_ipw_did_rc", "ipw_did_rc", "reg_did_rc", "twfe_did_rc")) {
    X <- if (fn == "twfe_did_rc") (if (cv == "x") Xl[, -1] else NULL) else Xl
    r <- do.call(fn, list(y = d$y, post = d$post, D = d$treat, covariates = X,
                          i.weights = wl, boot = FALSE))
    out[[key]][[fn]] <- list(att = unname(r$ATT), se = unname(r$se), lci = unname(r$lci), uci = unname(r$uci))
  }
}

# --- DDD: triple interaction regression, and triplediff on two periods -------
row <- function(m, nm, ...) {
  ct <- summary(m, ...)$coeftable; ci <- confint(m, ...)
  list(b = ct[nm, 1], se = ct[nm, 2], p = ct[nm, 4], lo = ci[nm, 1], hi = ci[nm, 2])
}
out$ddd_reg <- list()
for (cv in c("x", "none")) for (wt in c("w", "none")) {
  f <- if (cv == "x") y ~ treat * post * sub + x1 + x2 else y ~ treat * post * sub
  m <- if (wt == "w") feols(f, d, weights = ~w) else feols(f, d)
  for (v in c("iid", "hetero", "cluster")) {
    vc <- if (v == "cluster") ~cl else v
    out$ddd_reg[[paste(cv, wt, v, sep = "_")]] <- row(m, "treat:post:sub", vcov = vc)
  }
}
d$cohort <- ifelse(d$treat == 1, 2, 0); d$t2 <- d$post + 1
out$triplediff <- list()
for (cv in c("x", "none")) for (em in c("dr", "ipw", "reg")) {
  r <- ddd(yname = "y", tname = "t2", idname = "id", gname = "cohort", pname = "sub",
           xformla = if (cv == "x") ~ x1 + x2 else ~1, data = d,
           control_group = "nevertreated", base_period = "universal",
           est_method = em, panel = TRUE, boot = FALSE)
  out$triplediff[[paste(cv, em, sep = "_")]] <- list(
    att = unname(r$ATT), se = unname(r$se), lci = unname(r$lci), uci = unname(r$uci))
}

# --- stacked DiD: gaussian, weights / controls / coarser cluster / pooled ----
s <- rd_csv("stacked_did_panel.csv")
s$pop <- 1 + s$id %% 7
s$x <- ((s$id * 13 + s$year * 7) %% 29) / 10
s$region <- s$id %% 12
stk <- function(rule) do.call(rbind, lapply(sort(setdiff(unique(s$first_treat), 0)), function(g) {
  a <- s[s$year >= g - 3 & s$year <= g + 3, ]
  keep <- a$first_treat == g | a$first_treat == 0
  if (rule == "units") keep <- keep | a$first_treat > g + 3
  if (rule == "rows") keep <- keep | (a$first_treat > g & a$year < a$first_treat)
  a <- a[keep, ]
  a$coh <- g; a$rel <- a$year - g; a$tr <- as.integer(a$first_treat == g)
  a$uc <- paste(a$id, g); a$tc <- paste(a$year, g); a$tp <- a$tr * (a$rel >= 0)
  a
}))
out$stacked <- list()
for (rule in c("never", "units", "rows")) {
  a <- stk(rule); a$rf <- factor(a$rel)
  for (wt in c("w", "none")) for (cv in c("x", "none")) for (cl in c("id", "region")) {
    w <- if (wt == "w") ~pop else NULL
    cx <- if (cv == "x") "+ x" else ""
    mp <- feols(as.formula(paste("y ~ tp", cx, "| uc + tc")), a, weights = w)
    me <- feols(as.formula(paste("y ~ i(rf, tr, ref = '-1')", cx, "| uc + tc")), a, weights = w)
    V <- as.formula(paste0("~", cl))
    es <- lapply(c(-3, -2, 0:3), function(k) row(me, sprintf("rf::%d:tr", k), vcov = V))
    vv <- vcov(me, vcov = V); nm <- sprintf("rf::%d:tr", 0:3)
    b <- mean(coef(me)[nm]); se <- sqrt(sum(vv[nm, nm])) / 4
    G <- length(unique(a[[cl]]))
    out$stacked[[paste(rule, wt, cv, cl, sep = "_")]] <- list(
      n = nrow(a), pooled = row(mp, "tp", vcov = V), event = es,
      att = list(b = b, se = se, p = 2 * pt(-abs(b / se), G - 1),
                 lo = b - qt(.975, G - 1) * se, hi = b + qt(.975, G - 1) * se))
  }
}

# --- Goodman-Bacon on the balanced subpanel ----------------------------------
b <- rd_csv("scope_did2_bacon.csv")
b <- b[b$id %in% names(which(table(b$id) == 10)), ]
q <- bacon(y ~ d, data = b, id_var = "id", time_var = "t", quietly = TRUE)
out$bacon <- list(twfe = unname(coef(lm(y ~ d + factor(id) + factor(t), b))["d"]),
  rows = lapply(seq_len(nrow(q)), function(i) as.list(q[i, ])))

# --- rdbwselect --------------------------------------------------------------
r <- rd_csv("scope_did2_rd.csv")
bw <- function(...) {
  o <- suppressWarnings(rdbwselect(r$y, ..., all = TRUE))
  list(sel = rownames(o$bws), bws = unname(as.matrix(o$bws)))
}
out$rdbw <- list()
for (k in c("triangular", "epanechnikov", "uniform")) {
  out$rdbw[[paste0("covs_cluster_", k)]] <- bw(r$x, covs = r$z, cluster = r$g, kernel = k)
  out$rdbw[[paste0("p2_covs_", k)]] <- bw(r$x, covs = r$z, p = 2, kernel = k)
  out$rdbw[[paste0("p0fuzzy_", k)]] <- bw(r$x, fuzzy = r$d, kernel = k)
}
for (v in c("hc0", "hc1", "hc2", "hc3")) out$rdbw[[paste0("vce_", v)]] <- bw(r$x, vce = v)
for (v in c("cr1", "cr2", "cr3")) out$rdbw[[paste0("cl_", v)]] <- bw(r$x, vce = v, cluster = r$g)
out$rdbw$fuzzy_covs_cluster <- bw(r$x, fuzzy = r$d, covs = r$z, cluster = r$g)
out$rdbw$deriv1 <- bw(r$x, deriv = 1, p = 2)
out$rdbw$deriv1_fuzzy <- bw(r$x, deriv = 1, p = 2, fuzzy = r$d)
out$rdbw$cluster_missing <- bw(r$x, cluster = r$gmiss)
out$rdbw$mass_adjust_covs <- bw(r$xm, covs = r$z)
out$rdbw$mass_off_cluster <- bw(r$xm, cluster = r$g, masspoints = "off")
out$rdbw$regul0 <- bw(r$x, scaleregul = 0)
out$rdbw$nnmatch5 <- bw(r$x, nnmatch = 5)
out$rdbw$q3 <- bw(r$x, q = 3)

# --- gsynth ------------------------------------------------------------------
gs <- rd_csv("yuksel_aydede_gsynth.csv")
# The number of factors is fixed: with CV = TRUE r.cv depends on the seed
# (0 to 3 over twenty seeds on this data set).
gfit <- function(f, data, r) {
  o <- suppressMessages(gsynth(f, data = data, index = c("id", "time"), force = "two-way",
    CV = FALSE, r = r, se = FALSE, tol = 1e-12, parallel = FALSE))
  list(att_avg = o$att.avg, att = as.numeric(o$att))
}
one <- gs[!(gs$id %in% unique(gs$id[gs$D == 1])[-1]), ]
out$gsynth <- list(
  stag_nocov = lapply(0:3, function(r) gfit(Y ~ D_stag, gs, r)),
  one_nocov = lapply(0:3, function(r) gfit(Y ~ D, one, r)))

# --- augsynth ----------------------------------------------------------------
a <- rd_csv("synth_family_asc.csv")
a$trt <- as.integer(a$unit %in% c(1, 2) & a$time >= 14)
asc <- function(dat, form, ...) {
  o <- suppressWarnings(single_augsynth(form, unit, time, 14, dat, ...))
  p <- predict(o, att = TRUE)
  list(att = mean(p[as.numeric(names(p)) >= 14]), lambda = o$lambda)
}
a1 <- a[a$unit != 2, ]
out$augsynth <- list(
  one_ridge = asc(a1, y ~ trt, progfunc = "ridge", scm = TRUE),
  one_ridge_fixed = asc(a1, y ~ trt, progfunc = "ridge", scm = TRUE, lambda = 0.5),
  one_none = asc(a1, y ~ trt, progfunc = "none", scm = TRUE),
  one_none_fe = asc(a1, y ~ trt, progfunc = "none", scm = TRUE, fixedeff = TRUE),
  two_ridge_fe = asc(a, y ~ trt, progfunc = "ridge", scm = TRUE, fixedeff = TRUE),
  one_cov_fe = asc(a1, y ~ trt | x1 + x2, progfunc = "ridge", scm = TRUE, fixedeff = TRUE),
  one_cov = asc(a1, y ~ trt | x1 + x2, progfunc = "ridge", scm = TRUE))

# --- meta-learners: linear nuisances on fixed folds --------------------------
m <- rd_csv("scope_did2_learner.csv"); n <- nrow(m)
glm_ctl <- glm.control(epsilon = 1e-14, maxit = 100)
clip <- function(p) pmin(pmax(p, 0.01), 0.99)
F <- ~ x1 + x2 + x3
xval <- function(obs_w, fold = m$fold) {
  mu1 <- mu0 <- e <- my <- numeric(n)
  for (k in 0:4) {
    te <- fold == k; tr <- cbind(m, ww = obs_w)[!te, ]
    mu1[te] <- predict(lm(update(F, y ~ .), tr[tr$d == 1, ], weights = ww), m[te, ])
    mu0[te] <- predict(lm(update(F, y ~ .), tr[tr$d == 0, ], weights = ww), m[te, ])
    my[te] <- predict(lm(update(F, y ~ .), tr, weights = ww), m[te, ])
    e[te] <- predict(suppressWarnings(glm(update(F, d ~ .), quasibinomial, tr, weights = ww,
      control = glm_ctl)), m[te, ], type = "response")
  }
  e <- clip(e)
  list(mu1 = mu1, mu0 = mu0, my = my, e = e,
       phi = mu1 - mu0 + m$d * (m$y - mu1) / e - (1 - m$d) * (m$y - mu0) / (1 - e))
}
avg <- function(phi, obs_w) {
  f <- lm(phi ~ 1, weights = obs_w)
  s <- function(V) sqrt(V[1, 1])
  list(b = unname(coef(f)), se = s(vcovHC(f, "HC1")),
       se_cl = s(vcovCL(f, m$g, type = "HC1")))
}
u <- rep(1, n); nu <- xval(u); nw <- xval(m$w)
ry <- m$y - nu$my; rd <- m$d - nu$e
t1 <- m[m$d == 1, ]; t0 <- m[m$d == 0, ]
l1 <- lm(update(F, y ~ .), t1); l0 <- lm(update(F, y ~ .), t0)
t1$D <- t1$y - predict(l0, t1); t0$D <- predict(l1, t0) - t0$y
ef <- clip(predict(glm(update(F, d ~ .), binomial, m, control = glm_ctl), type = "response"))
sl <- lm(update(F, y ~ d + .), m)
m$phi <- nu$phi; m$pr <- ry / rd; m$wr <- rd^2
# continuous treatment: partially linear coefficient on cross-fitted residuals
plr <- function(obs_w, fold = m$fold) {
  yr <- ar <- numeric(n)
  for (k in 0:4) {
    te <- fold == k; tr <- cbind(m, ww = obs_w)[!te, ]
    yr[te] <- m$yc[te] - predict(lm(update(F, yc ~ .), tr, weights = ww), m[te, ])
    ar[te] <- m$a[te] - predict(lm(update(F, a ~ .), tr, weights = ww), m[te, ])
  }
  f <- lm(yr ~ 0 + ar, weights = obs_w)
  # vcovHC "HC0" times n / (n - 1), and clusters times G / (G - 1)
  G <- length(unique(m$g))
  list(b = unname(coef(f)), se = sqrt(vcovHC(f, "HC0")[1, 1] * n / (n - 1)),
       se_cl = sqrt(vcovCL(f, m$g, type = "HC0", cadjust = FALSE)[1, 1] * G / (G - 1)),
       pseudo = yr / ar, wt = ar^2)
}
pc <- plr(u); pw <- plr(m$w); m$pp <- pc$pseudo; m$ppw <- pc$wt
fit <- function(f) unname(predict(f, m))
out$meta_learner <- list(
  ate = avg(nu$phi, u), ate_w = avg(nw$phi, m$w), plr = pc[1:3], plr_w = pw[1:3],
  # the same on folds drawn over rows (clustered SEs not used)
  ate_row = avg(xval(u, m$fold_row)$phi, u), ate_w_row = avg(xval(m$w, m$fold_row)$phi, m$w),
  plr_row = plr(u, m$fold_row)[1:3], plr_w_row = plr(m$w, m$fold_row)[1:3],
  cate = list(
    s = unname(rep(coef(sl)["d"], n)), t = fit(l1) - fit(l0),
    x = ef * fit(lm(update(F, D ~ .), t0)) + (1 - ef) * fit(lm(update(F, D ~ .), t1)),
    r = fit(lm(update(F, pr ~ .), m, weights = wr)), dr = fit(lm(update(F, phi ~ .), m)),
    r_continuous = fit(lm(update(F, pp ~ .), m, weights = ppw))))
writeLines(toJSON(out, digits = NA, auto_unbox = TRUE, null = "null"),
           file.path(here, "scope_did2_R.json"))
