# R references for the 2026-12-20 synthetic-control comparisons
# (tests/reference_parity/test_dec20_synth_R_parity.py).
#
#   python _generate_dec20_synth_data.py
#   R_LIBS=~/.statspai-rlib-pc-synth Rscript _generate_dec20_synth_R.R
#
# scinference (authors' package of the debiased t-test), synthdid, GeoLift
# 2.7.5 (github.com/facebookincubator/GeoLift-Legacy) and quadprog are run
# as black boxes on the CSVs written by the data generator. Writes
# dec20_synth_R.json with 17 significant digits.
suppressMessages({
  library(scinference); library(synthdid); library(GeoLift)
  library(quadprog); library(jsonlite)
})
out <- list(meta = list(
  R = R.version.string,
  scinference = as.character(packageVersion("scinference")),
  synthdid = as.character(packageVersion("synthdid")),
  GeoLift = as.character(packageVersion("GeoLift")),
  augsynth = as.character(packageVersion("augsynth")),
  quadprog = as.character(packageVersion("quadprog"))
))

# exact simplex-constrained least squares (strictly convex: T0 > J)
simplex_ls <- function(y, X) {
  J <- ncol(X)
  s <- solve.QP(crossprod(X), drop(crossprod(X, y)),
                cbind(rep(1, J), diag(J)), c(1, rep(0, J)), meq = 1)
  s$solution
}

# ---- synth_ttest: scinference(inference_method = "ttest") ----------------
d <- read.csv("dec20_synth_panel.csv")
wide <- reshape(d, idvar = "time", timevar = "unit", direction = "wide")
wide <- wide[order(wide$time), ]
donors <- paste0("c", 1:8)
Y1 <- wide[["y.T"]]
Y0 <- as.matrix(wide[, paste0("y.", donors)])
tt <- list()
for (K in 2:4) for (a in c(0.05, 0.1)) {
  r <- scinference(Y1, Y0, T1 = 8, T0 = 24, inference_method = "ttest",
                   K = K, alpha = a)
  tt[[length(tt) + 1]] <- list(K = K, alpha = a, att = r$att, se = r$se,
                               lb = r$lb, ub = r$ub)
}
out$ttest <- tt

# ---- synthdid_placebo -----------------------------------------------------
d$treat <- as.integer(d$unit == "T" & d$time >= 25)
s <- panel.matrices(d, unit = "unit", time = "time", outcome = "y",
                    treatment = "treat")
T0p <- floor(s$T0 * s$T0 / ncol(s$Y))
Yp <- s$Y[, 1:s$T0]
e_sdid <- synthdid_estimate(s$Y, s$N0, s$T0)
pl <- list(placebo_T0 = T0p, sdid = c(synthdid_placebo(e_sdid)))
# synthdid 0.0.9: synthdid_placebo() stops for an sc_estimate fit ("formal
# argument ... matched by multiple actual arguments"). The error is
# recorded, and the placebo is formed as documented: the same estimator,
# with the options stored in the fit, on the pre-period panel. The same
# construction for did_estimate is checked against synthdid_placebo itself.
e_sc <- sc_estimate(s$Y, s$N0, s$T0)
pl$sc_error <- tryCatch({synthdid_placebo(e_sc); ""},
                        error = function(e) conditionMessage(e))
pl$sc <- c(do.call(synthdid_estimate, c(
  list(Y = Yp, N0 = s$N0, T0 = T0p, weights = list(lambda = rep(0, T0p))),
  attr(e_sc, "opts"))))
e_did <- did_estimate(s$Y, s$N0, s$T0)
pl$did <- c(synthdid_placebo(e_did))
pl$did_reconstructed <- c(do.call(synthdid_estimate, c(
  list(Y = Yp, N0 = s$N0, T0 = T0p,
       weights = list(lambda = rep(1 / T0p, T0p),
                      omega = rep(1 / s$N0, s$N0))),
  attr(e_did, "opts"))))
# in-space placebos: each control in turn as the treated unit, the real
# treated unit set aside
Yc <- s$Y[1:s$N0, ]
unit_pl <- list()
for (j in seq_len(s$N0)) {
  Yj <- rbind(Yc[-j, ], Yc[j, , drop = FALSE])
  unit_pl[[rownames(Yc)[j]]] <- list(
    sdid = c(synthdid_estimate(Yj, s$N0 - 1, s$T0)),
    did = c(did_estimate(Yj, s$N0 - 1, s$T0)))
}
pl$unit <- unit_pl
out$synthdid_placebo <- pl

# ---- sequential_sdid: synthdid on each cohort's sub-panel -----------------
g <- read.csv("synth_rest_stag.csv")
coh <- sort(setdiff(unique(g$cohort), 0))
sq <- list()
for (i in seq_along(coh)) {
  k <- coh[i]
  tmax <- if (i < length(coh)) coh[i + 1] - 1 else max(g$time)
  sub <- g[(g$cohort == 0 | g$cohort >= k) & g$time <= tmax, ]
  sub$treat <- as.integer(sub$cohort == k & sub$time >= k)
  m <- panel.matrices(sub, unit = "unit", time = "time", outcome = "y",
                      treatment = "treat")
  e <- synthdid_estimate(m$Y, m$N0, m$T0)
  sq[[i]] <- list(cohort = k, n_treated = nrow(m$Y) - m$N0, att = c(e),
                  se_jackknife = sqrt(c(vcov(e, method = "jackknife"))))
}
out$sequential_sdid <- sq

# ---- geolift: GeoLift(model = "none", fixed_effects = FALSE) -------------
geo <- read.csv("dec20_synth_geo.csv")
gd <- data.frame(location = tolower(geo$geo), time = geo$week, Y = geo$sales)
gl <- suppressMessages(GeoLift(
  Y_id = "Y", data = gd, locations = c("a", "b"), treatment_start_time = 31,
  treatment_end_time = 40, model = "none", fixed_effects = FALSE))
gw <- reshape(geo, idvar = "week", timevar = "geo", direction = "wide")
gw <- gw[order(gw$week), ]
ctrl <- sprintf("g%02d", 1:10)
ybar <- (gw[["sales.A"]] + gw[["sales.B"]]) / 2
X <- as.matrix(gw[, paste0("sales.", ctrl)])
w_qp <- simplex_ls(ybar[1:30], X[1:30, ])
yhat_qp <- drop(X %*% w_qp)
out$geolift <- list(
  att = gl$inference$ATT, perc_lift_printed = gl$inference$Perc.Lift,
  incremental = gl$incremental,
  weights = setNames(as.list(gl$results$weights[, 1]),
                     rownames(gl$results$weights)),
  gap = gl$summary$att$Estimate,
  quadprog = list(weights = setNames(as.list(w_qp), ctrl),
                  att = mean(ybar[31:40] - yhat_qp[31:40]),
                  perc_lift = 100 * (sum(ybar[31:40]) - sum(yhat_qp[31:40])) /
                    sum(yhat_qp[31:40])))

# ---- deterministic cores of two functions without a reference -------------
# synth_experimental_design: leave-one-out synthetic-control pre-period MSPE
pre <- as.matrix(wide[wide$time <= 24, paste0("y.", c(donors, "T"))])
colnames(pre) <- c(donors, "T")
out$loo_pre_mspe <- lapply(setNames(colnames(pre), colnames(pre)), function(u) {
  X <- pre[, colnames(pre) != u]
  mean((pre[, u] - X %*% simplex_ls(pre[, u], X))^2)
})
# synth_survival: simplex least squares on the complementary log-log scale
sv <- read.csv("dec20_synth_survival.csv")
sw <- reshape(sv[, c("arm", "month", "surv")], idvar = "month",
              timevar = "arm", direction = "wide")
sw <- sw[order(sw$month), ]
arms <- paste0("d", 1:6)
cll <- function(p) log(-log(pmin(pmax(p, 1e-6), 1 - 1e-6)))
L0 <- cll(as.matrix(sw[, paste0("surv.", arms)]))
L1 <- cll(sw[["surv.trt"]])
w_sv <- simplex_ls(L1[1:12], L0[1:12, ])
cf <- exp(-exp(drop(L0 %*% w_sv)))
out$survival <- list(weights = setNames(as.list(w_sv), arms),
                     counterfactual = cf, gap = sw[["surv.trt"]] - cf)

writeLines(toJSON(out, digits = 17, auto_unbox = TRUE, pretty = TRUE),
           "dec20_synth_R.json")
