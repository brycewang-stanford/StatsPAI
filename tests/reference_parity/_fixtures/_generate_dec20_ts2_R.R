# R references of test_dec20_ts2_parity.py. Every package is run as a black
# box on the dec20_ts2_*.csv files written by _generate_dec20_ts2_data.py.
# Output: dec20_ts2_R.json (full double precision). Run in this folder:
#   R_LIBS=$HOME/.statspai-rlib-pc-ts2 Rscript _generate_dec20_ts2_R.R
# GVARX 1.4 is archived on CRAN (2026-08-21); it was installed from
#   https://cran.r-project.org/src/contrib/Archive/GVARX/GVARX_1.4.tar.gz
suppressPackageStartupMessages({
  library(jsonlite); library(TSA); library(NTS); library(MTS); library(midasr)
  library(panelvar); library(forecastdom); library(murphydiagram)
  library(GVARX); library(MSTest); library(vars); library(urca)
})
options(digits = 17)
quiet <- function(e) { sink(nullfile()); on.exit(sink()); suppressWarnings(force(e)) }
# numbers printed by a function that returns nothing
printed <- function(e) {
  txt <- suppressWarnings(capture.output(force(e)))
  lapply(txt, function(s) as.numeric(regmatches(s,
    gregexpr("-?[0-9]+\\.?[0-9]*(e[-+]?[0-9]+)?", s))[[1]]))
}
pk <- c("TSA", "NTS", "MTS", "midasr", "panelvar", "forecastdom", "murphydiagram",
        "GVARX", "MSTest", "vars", "urca")
out <- list(versions = c(list(R = R.version.string),
  sapply(pk, function(p) as.character(packageVersion(p)), simplify = FALSE)))

uni <- read.csv("dec20_ts2_uni.csv")
err <- read.csv("dec20_ts2_errors.csv")
multi <- as.matrix(read.csv("dec20_ts2_multi.csv")[, c("r1", "r2", "r3")])
high <- read.csv("dec20_ts2_high.csv")
low <- read.csv("dec20_ts2_low.csv")
pan <- read.csv("dec20_ts2_panel.csv")
glob <- read.csv("dec20_ts2_global.csv")
wts <- read.csv("dec20_ts2_weights.csv")

message("TSA::eacf")
# ---- TSA::eacf -------------------------------------------------------------
e <- quiet(TSA::eacf(uni$arma11, 5, 8))
out$eacf <- list(table = unname(e$eacf), symbol = unname(e$symbol))
e2 <- quiet(TSA::eacf(uni$bilinear))
out$eacf_default <- list(table = unname(e2$eacf), symbol = unname(e2$symbol))

# ---- TSA::BoxCox.ar --------------------------------------------------------
pdf(NULL)
bc <- function(...) {
  r <- quiet(TSA::BoxCox.ar(uni$positive, ...))
  list(lambda = r$lambda, loglike = r$loglike, mle = r$mle, ci = r$ci)
}
out$boxcox <- list(yw = bc(method = "yule-walker"), mle = bc(),
                   yw_grid = bc(lambda = seq(-1, 1, 0.05), method = "yule-walker"))
out$boxcox$log_order_mle <- ar(log(uni$positive / (max(uni$positive) + 1)),
                               method = "mle")$order

# ---- TSA::Keenan.test, TSA::Tsay.test, NTS::F.test --------------------------
x <- uni$bilinear
out$keenan <- list(auto = quiet(TSA::Keenan.test(x)), order3 = quiet(TSA::Keenan.test(x, order = 3)),
                   order1 = quiet(TSA::Keenan.test(x, order = 1)))
# Tsay.test and F.test return their statistic rounded to four significant digits
out$tsay <- list(auto = quiet(TSA::Tsay.test(x)), order3 = quiet(TSA::Tsay.test(x, order = 3)),
                 order5 = quiet(TSA::Tsay.test(x, order = 5)))
out$nts_ftest <- lapply(list(c(3, 1.0), c(4, 1.5), c(5, 2.0)), function(a) {
  r <- quiet(NTS::F.test(x, a[1], thres = a[2]))
  list(order = a[1], thres = a[2], stat = r$test.stat, p = r$p.value)
})
# The same F tests at full precision from the two regressions that define
# them (stats::lm, stats::anova): the autoregression with an intercept, and
# the autoregression plus the regressors under test.
lagmat <- function(y, m) sapply(1:m, function(j) y[(m + 1 - j):(length(y) - j)])
nested_f <- function(y, m, extra) {
  Y <- y[(m + 1):length(y)]; L <- lagmat(y, m)
  f0 <- lm(Y ~ L); Z <- extra(L, f0)
  a <- anova(f0, lm(Y ~ L + Z))
  list(order = m, stat = a$F[2], p = a[["Pr(>F)"]][2], df1 = a$Df[2], df2 = a$Res.Df[2])
}
products <- function(L, f0) {
  m <- ncol(L); do.call(cbind, lapply(1:m, function(i) sapply(i:m, function(j) L[, i] * L[, j])))
}
out$tsay_lm <- lapply(c(2, 3, 5), function(m) nested_f(x, m, products))
out$keenan_lm <- lapply(c(1, 2, 3), function(m) nested_f(x, m, function(L, f0) fitted(f0)^2))

# ---- NTS::PRnd (prints, returns NULL) ---------------------------------------
out$prnd <- lapply(c(5, 10, 20), function(m) {
  p <- printed(NTS::PRnd(x, m = m))
  list(lags = m, lambda = p[[1]][1], stat = p[[2]][1], p = p[[2]][2])
})

# ---- MTS::mq, MTS::MarchTest ------------------------------------------------
# mq only prints a rounded table: its matrix is read by adding return(QM) to
# a copy of the function (the name is the one of the printed object).
mq_full <- MTS::mq
body(mq_full)[[length(body(mq_full)) + 1]] <- quote(return(QM))
v2 <- vars::VAR(multi, p = 2, type = "const")
rs <- resid(v2)
out$mq <- list(
  raw = unname(quiet(mq_full(multi, lag = 6))),
  var2_resid = unname(quiet(mq_full(rs, lag = 6, adj = 18))),
  one = unname(quiet(mq_full(multi[, 1], lag = 4)))
)
march <- function(z, m) {
  p <- printed(MTS::MarchTest(z, lag = m))
  p <- p[sapply(p, length) >= 2]
  # the robust line starts with the "5" of "(5%)"
  p[[4]] <- tail(p[[4]], 2)
  list(lags = m, stat = sapply(p, `[`, 1), p = sapply(p, `[`, 2))
}
out$march <- list(raw5 = march(multi, 5), raw10 = march(multi, 10), resid4 = march(rs, 4),
                  two = march(multi[, 1:2], 3))
out$var2_resid_head <- unname(rs[1:2, ])

message("midasr ---")
# ---- midasr -----------------------------------------------------------------
xh <- high$x; zh <- high$z; y <- low$y; y2 <- low$y2
out$mls <- list(x12 = unname(mls(xh, 0:11, 3)), x4 = unname(mls(xh, 0:3, 3)),
                z7 = unname(mls(zh, 0:6, 3)))
pack <- function(f) list(coef = unname(coef(f)), names = names(coef(f)),
  se = unname(sqrt(diag(vcov(f)))), ssr = sum(residuals(f)^2), n = length(residuals(f)))
bfgs <- list(reltol = 1e-15, maxit = 10000)
out$midas <- list(
  nealmon2 = pack(midas_r(y ~ mls(xh, 0:11, 3, nealmon), start = list(xh = c(1, 0, 0)),
    weight_gradients = list(nealmon = nealmon_gradient), Ofunction = "optim",
    method = "BFGS", control = bfgs)),
  nealmon1 = pack(midas_r(y ~ mls(xh, 0:11, 3, nealmon), start = list(xh = c(1, 0)),
    weight_gradients = list(nealmon = nealmon_gradient), Ofunction = "optim",
    method = "BFGS", control = bfgs)),
  nbeta = pack(midas_r(y ~ mls(xh, 0:11, 3, nbeta), start = list(xh = c(1, 1.5, 3)),
    weight_gradients = list(nbeta = nbeta_gradient), Ofunction = "optim",
    method = "BFGS", control = bfgs)),
  two = pack(midas_r(y2 ~ mls(xh, 0:11, 3, nealmon) + mls(zh, 0:5, 3, nealmon),
    start = list(xh = c(1, 0, 0), zh = c(1, 0, 0)),
    weight_gradients = list(nealmon = nealmon_gradient), Ofunction = "optim",
    method = "BFGS", control = bfgs)),
  umidas = pack(lm(y ~ mls(xh, 0:5, 3)))
)
out$midas_weights <- list(nealmon = nealmon(c(2, 0.5, -0.1), 5), nbeta = nbeta(c(2, 1.5, 3), 5))

message("panelvar::pvargmm")
# ---- panelvar::pvargmm ------------------------------------------------------
pv <- function(...) {
  f <- quiet(pvargmm(dependent_vars = c("y1", "y2"), data = pan,
    panel_identifier = c("id", "year"), system_instruments = FALSE,
    min_instr_dependent_vars = 2L, ...))
  h <- hansen_j_test(f)
  list(first = unname(f$first_step), se_first = unname(f$standard_error_first_step),
       second = unname(f$second_step), se_second = unname(f$standard_error_second_step),
       colnames = colnames(f$first_step), rownames = rownames(f$first_step),
       n = f$nof_observations, groups = f$nof_groups, J = h$statistic, J_df = h$parameter,
       J_p = h$p.value, n_instruments = h$nof_instruments)
}
out$panelvar <- list(
  fod_two = pv(lags = 1, transformation = "fod", steps = "twostep", max_instr_dependent_vars = 99L),
  fod_one = pv(lags = 1, transformation = "fod", steps = "onestep", max_instr_dependent_vars = 99L),
  fd_two = pv(lags = 1, transformation = "fd", steps = "twostep", max_instr_dependent_vars = 99L),
  fd_one = pv(lags = 1, transformation = "fd", steps = "onestep", max_instr_dependent_vars = 99L),
  fod_max3 = pv(lags = 1, transformation = "fod", steps = "twostep", max_instr_dependent_vars = 4L),
  lag2_collapse = pv(lags = 2, transformation = "fod", steps = "twostep",
                     max_instr_dependent_vars = 3L, collapse = TRUE)
)

message("forecastdom:")
# ---- forecastdom: Clark-West and Giacomini-White -----------------------------
# the small model forecasts zero, so the outcome is e1 and f2 = e1 - e2
cw <- cw_test(err$e1, err$e2, rep(0, nrow(err)), err$e1 - err$e2)
out$cw <- list(stat = cw$statistic, p = cw$pvalue, n = cw$n)
gw <- function(...) { g <- gw_test(err$e1, err$e2, ...); list(stat = g$statistic, p = g$pvalue, df = g$df, n = g$n) }
out$gw_forecastdom <- list(lag_se = gw(), lag_ae = gw(loss = "AE"),
  const_se = gw(instruments = matrix(1, nrow(err), 1)))

message("murphydiagram::")
# ---- murphydiagram::fluctuation_test ----------------------------------------
l1 <- err$e1^2; l2 <- err$e2^2
fl <- function(mu, L, ...) {
  r <- quiet(fluctuation_test(l1, l2, mu = mu, lag_truncate = L, ...))
  list(mu = mu, lag = L, time = r$df$time, path = r$df$dmstat, cv = r$CV[2])
}
out$fluctuation <- list(fl(0.3, 2), fl(0.5, 0), fl(0.2, 4), fl(0.5, 3))
out$fluctuation_abs <- (function() {
  r <- quiet(fluctuation_test(abs(err$e1), abs(err$e2), mu = 0.4, lag_truncate = 1))
  list(mu = 0.4, lag = 1, path = r$df$dmstat)
})()
out$fluctuation_cv <- lapply(c(0.05, 0.1), function(a) list(alpha = a,
  mu = seq(0.1, 0.9, 0.1),
  cv = sapply(seq(0.1, 0.9, 0.1), function(m)
    quiet(fluctuation_test(l1, l2, mu = m, conf_level = a))$CV[2])))

message("GVARX:")
# ---- GVARX: unit VARX* models and the stacked matrices ----------------------
# weight.matrix holds the weights of unit i in COLUMN i; ours has them in rows
W <- t(as.matrix(wts[, -1])); colnames(W) <- wts$unit
dates <- as.character(seq(as.Date("2000-01-01"), by = "month", length.out = 120))
gd <- data.frame(ID = glob$unit, Time = dates[glob$period], gdp = glob$gdp, inf = glob$inf)
gv <- function(p) {
  s <- quiet(GVAR_GF(data = gd, p = p, type = "const", ic = "AIC", weight.matrix = W))
  m <- quiet(GVARest(data = gd, p = p, lag.max = NULL, type = "const", ic = "AIC", weight.matrix = W))
  eqs <- lapply(m$gvar, function(unit) lapply(coef(unit), function(tab)
    list(terms = rownames(tab), b = unname(tab[, 1]), se = unname(tab[, 2]))))
  names(eqs) <- NULL
  r <- list(p = p, lags = s$lagmatrix$lags, G0 = unname(s$G0), G1 = unname(s$G1),
    F1 = unname(s$F1), resid = unname(as.matrix(s$RESID)), resid_names = colnames(s$RESID),
    equations = eqs, n = nrow(s$RESID))
  if (p == 2) { r$G2 <- unname(s$G2); r$F2 <- unname(s$F2) }
  r
}
out$gvar <- list(p1 = gv(1), p2 = gv(2))

message("MSTest:")
# ---- MSTest: likelihood-ratio test of one regime against two -----------------
# The observed statistic from the two models MSTest::LMCLRTest fits (Nmdl, and
# HMmdl by EM). The Monte Carlo p-value of LMCLRTest is not frozen: it is
# random, and with one start per replicate the call stops ("LRT_0 is
# negative").
h1 <- list(msmu = TRUE, msvar = FALSE, getSE = FALSE, method = "EM",
           use_diff_init = 5, thtol = 1e-10, maxit = 5000)
ms <- function(n) {
  set.seed(20261220)
  Y <- matrix(uni$msw[1:n], ncol = 1)
  m0 <- quiet(Nmdl(Y, control = list(const = TRUE, getSE = FALSE)))
  m1 <- quiet(HMmdl(Y, k = 2, control = h1))
  list(n = n, ll0 = m0$logLike, ll1 = m1$logLike, LRT_0 = 2 * (m1$logLike - m0$logLike),
       theta1 = as.numeric(m1$theta), theta1_names = names(m1$theta))
}
out$mstest <- list(n150 = ms(150), n300 = ms(300))

message("vars::VAR on")
# ---- vars::VAR on the stacked mixed-frequency vector ------------------------
xm <- matrix(high$x, ncol = 3, byrow = TRUE); colnames(xm) <- c("x_1", "x_2", "x_3")
st <- cbind(xm, y = low$y)
vr <- function(p) {
  v <- vars::VAR(st, p = p, type = "const")
  eq <- lapply(v$varresult, function(m) { s <- summary(m)$coefficients
    list(terms = rownames(s), b = unname(s[, 1]), se = unname(s[, 2])) })
  list(p = p, equations = eq, loglik = as.numeric(logLik(v)), n = v$obs)
}
out$mfvar_vars <- list(l1 = vr(1), l2 = vr(2))

message("urca::cajolst:")
# ---- urca::cajolst: rejection rate without cointegration --------------------
# two independent random walks, 100 periods, a level shift of 5 at period 61,
# K = 2; nominal level 5 percent. A few draws fail inside cajolst (embed).
set.seed(20261220)
reps <- 400; rej <- 0; fail <- 0
for (i in 1:reps) {
  z <- cbind(cumsum(rnorm(100)), cumsum(rnorm(100))); z[61:100, 1] <- z[61:100, 1] + 5
  r <- try(quiet(cajolst(data.frame(a = z[, 1], b = z[, 2]), trend = FALSE, K = 2)), silent = TRUE)
  if (inherits(r, "try-error")) { fail <- fail + 1; next }
  k <- nrow(r@cval); rej <- rej + (r@teststat[k] > r@cval[k, 2])
}
out$cajolst_size <- list(reps = reps, failed = fail, rejections = rej,
                         rate = rej / (reps - fail), nominal = 0.05)

write_json(out, "dec20_ts2_R.json", digits = NA, auto_unbox = TRUE, matrix = "rowmajor",
           null = "null", pretty = FALSE)
