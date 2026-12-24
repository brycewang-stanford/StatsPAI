# Second-side references in R for
#   sp.power_onecorrelation  pwrss::power.z.onecor, pwr::pwr.r.test
#   sp.mi_test               mitml::testConstraints(method = "D1"), mice::D1
#   sp.fv pv pmt nper       FinCal (its discount.rate overflows on these cases)
#   sp.interest_rate ipmt ppmt irr npv  jrvFinance, FinCal
# Run from the repository root, before the Stata generator (it writes the
# inputs of the annuity and cash-flow cases for Stata):
#   Rscript tests/reference_parity/_fixtures/_generate_side_s1_other_R.R
suppressMessages({library(jsonlite); library(mice)})
fix <- "tests/reference_parity/_fixtures"
for (p in c("pwrss", "pwr", "mitml", "FinCal", "jrvFinance"))
  if (!requireNamespace(p, quietly = TRUE)) install.packages(p)
out <- list()

# ---- one correlation ---------------------------------------------------------
g <- list(c(50, .3, 0, .05, 2), c(100, .3, 0, .01, 2), c(40, .5, .2, .05, 1),
          c(60, -.4, -.1, .05, 2), c(25, .6, .3, .1, 2))
out$onecor <- lapply(g, function(a) {
  r <- pwrss::power.z.onecor(rho = a[2], null.rho = a[3], n = a[1], alpha = a[4],
    alternative = if (a[5] == 2) "two.sided" else "one.sided", verbose = 0)
  list(n = a[1], r = a[2], r0 = a[3], alpha = a[4], sides = a[5], power = r$power)
})
out$onecor_n <- pwrss::power.z.onecor(rho = .3, null.rho = 0, power = .8,
  alpha = .05, alternative = "two.sided", ceil.n = FALSE, verbose = 0)$n
out$pwr_r <- pwr::pwr.r.test(n = 50, r = .3)$power

# ---- tests after imputation ----------------------------------------------------
d <- read.csv(file.path(fix, "mi_test_flong.csv"), check.names = FALSE)
fits <- function(m, n, f) as.mira(lapply(seq_len(m), function(j)
  lm(f, d[d[["_mi_m"]] == j & d[["_mi_id"]] <= n, ])))
out$mi <- list()
for (k in list(c(8, 400), c(5, 30), c(4, 30), c(5, 15))) {
  a <- fits(k[1], k[2], y ~ x1 + x2 + x3); b <- fits(k[1], k[2], y ~ x1)
  one <- function(x) as.list(setNames(as.numeric(x$result[1, 1:4]), c("F", "df1", "df2", "p")))
  tc <- function(meth, df) {
    r <- mitml::testConstraints(a$analyses, constraints = c("x2", "x3"),
                                method = meth, df.com = df)$test
    as.list(setNames(as.numeric(r[1, 1:4]), c("F", "df1", "df2", "p")))
  }
  out$mi[[length(out$mi) + 1]] <- list(m = k[1], n = k[2],
    d1_small = one(D1(a, b)), d1_large = one(D1(a, b, dfcom = 1e12)),
    mitml_small = tc("D1", k[2] - 4), mitml_large = tc("D1", NULL))
}

# ---- time value of money --------------------------------------------------------
J <- fromJSON(file.path(fix, "time_value_npf.json"), simplifyVector = FALSE)
ann <- do.call(rbind, lapply(J$ann, function(e)
  data.frame(rate = e$rate, n = e$n, pv = e$pv, fv = e$fv, when = e$when,
             per = e$per, pmt = e$pmt)))
fmt <- function(x) format(x, digits = 17, trim = TRUE, scientific = FALSE)
write.csv(data.frame(lapply(ann, fmt)), file.path(fix, "side_s1_fin_ann.csv"),
          row.names = FALSE, quote = FALSE)
flows <- lapply(J$irr, function(e) unlist(e[[1]]))
write.csv(do.call(rbind, lapply(seq_along(flows), function(i)
  data.frame(id = i, t = seq_along(flows[[i]]) - 1, cf = flows[[i]]))),
  file.path(fix, "side_s1_fin_flows.csv"), row.names = FALSE, quote = FALSE)
out$ann <- lapply(seq_len(nrow(ann)), function(i) with(ann[i, ], {
  k <- 1 + rate * when
  b <- FinCal::fv(rate, per - 1, pv, pmt, when)       # balance after per - 1
  br <- jrvFinance::annuity.instalment.breakup(rate, n, pv = pv,
    immediate.start = when == 1, period.no = per)
  list(
    pmt = FinCal::pmt(rate, n, pv, fv, when),
    fv = FinCal::fv(rate, n, pv, 0.9 * pmt, when),
    pv = FinCal::pv(rate, n, fv, pmt, when),
    nper = FinCal::n.period(rate, pv, fv, pmt, when),
    rate_jrv = tryCatch(jrvFinance::annuity.rate(n, instalment = 1,
      pv = jrvFinance::annuity.pv(rate, n, immediate.start = when == 1),
      immediate.start = when == 1), error = function(e) NA),
    ipmt = b * rate / k,
    interest0 = br$interest.part, principal0 = br$principal.part)
}))
# every period of one annuity, paid at the end and at the start of the periods
out$schedule <- lapply(c(FALSE, TRUE), function(s) lapply(1:6, function(k)
  jrvFinance::annuity.instalment.breakup(0.05, 6, pv = 1000,
    immediate.start = s, period.no = k)))
out$irr <- lapply(flows, function(f) {
  r <- tryCatch(jrvFinance::irr(f, toler = 1e-13, convergence = 1e-15), error = function(e) NA)
  list(jrv = r, fincal = tryCatch(FinCal::irr(f), error = function(e) NA))
})
out$npv <- lapply(flows, function(f)
  list(jrv = jrvFinance::npv(f, 0.06, immediate.start = TRUE), fincal = FinCal::npv(0.06, f)))
write_json(out, file.path(fix, "side_s1_other_R.json"), digits = I(17),
           auto_unbox = TRUE, na = "null")
