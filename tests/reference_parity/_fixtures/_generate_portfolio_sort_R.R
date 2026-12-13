# R references for sp.assign_portfolios / sp.portfolio_sort.
#   Rscript _generate_portfolio_sort_R.R     (from this directory)
# tidyfinance (MIT) forms the portfolios and their returns; sandwich gives
# the Newey-West standard errors of the means and of the factor regressions.
#
# stats::quantile() can miss a breakpoint that falls on an observation by one
# unit in the last place (quantile(1:11, 0.6000000000000001) is
# 7.0000000000000009), and that stock then lands one portfolio too low. The
# main runs therefore pass a breakpoint function that puts such a breakpoint
# back on the observation; `uni_raw` is the package's own default, kept to
# show the difference.
suppressMessages({library(tidyfinance); library(sandwich); library(jsonlite)})
d <- read.csv("portfolio_sort_data.csv")
d$date <- as.Date("2000-01-01") + 31 * d$month
d$date <- as.Date(format(d$date, "%Y-%m-01"))
names(d)[names(d) == "id"] <- "permno"
d$ret_excess <- d$ret
d$mktcap_lag <- d$size
d$exchange <- ifelse(d$exchcd == 1, "NYSE", "OTHER")
dates <- sort(unique(d$date))
fac <- unique(d[, c("date", "mkt", "smb")])
fac <- fac[order(fac$date), ]

snapped <- function(data, sorting_variable, breakpoint_options, data_options = NULL) {
  b <- compute_breakpoints(data, sorting_variable, breakpoint_options, data_options)
  x <- sort(unique(data[[sorting_variable]]))
  near <- x[vapply(b, function(v) which.min(abs(x - v)), 1L)]
  # the error is of the size of the values interpolated between, not of the
  # breakpoint, which can be near zero; the data carry 8 decimals
  ifelse(abs(b - near) <= 8 * .Machine$double.eps * max(abs(x)), near, b)
}
run <- function(vars, how, main, second = NULL, points = snapped) {
  r <- compute_portfolio_returns(d, vars, how, breakpoint_options_main = main,
                                 breakpoint_options_secondary = second,
                                 breakpoint_function_main = points,
                                 breakpoint_function_secondary = points, quiet = TRUE)
  r <- r[order(r$portfolio, r$date), ]
  list(ew = r$ret_excess_ew, vw = r$ret_excess_vw, portfolio = r$portfolio)
}
nw <- function(y, lag) {
  f1 <- lm(y ~ 1); f2 <- lm(y ~ fac$mkt + fac$smb)
  v <- function(f) sqrt(diag(NeweyWest(f, lag = lag, prewhite = FALSE, adjust = TRUE)))
  list(mean = unname(coef(f1)), se = unname(v(f1)), coef = unname(coef(f2)), coef_se = unname(v(f2)))
}
ten <- breakpoint_options(n_portfolios = 10)
five <- breakpoint_options(n_portfolios = 5)
out <- list(
  versions = list(R = R.version.string, tidyfinance = as.character(packageVersion("tidyfinance")),
                  sandwich = as.character(packageVersion("sandwich"))),
  uni = run("signal", "univariate", ten),
  uni_raw = run("signal", "univariate", ten, points = compute_breakpoints),
  uni_nyse = run("signal", "univariate", breakpoint_options(n_portfolios = 10, breakpoints_exchanges = "NYSE")),
  uni_cuts = run("signal", "univariate", breakpoint_options(percentiles = c(0.3, 0.7))),
  uni_ties = run("price", "univariate", five),
  indep = run(c("signal", "size"), "bivariate-independent", five, breakpoint_options(n_portfolios = 2)),
  dep = run(c("signal", "size"), "bivariate-dependent", five, five))
spread <- function(x, k) x[(length(x) - length(dates) + 1):length(x)] - x[1:length(dates)]
out$nw_ew_lag0 <- nw(spread(out$uni$ew), 0)
out$nw_ew_lag6 <- nw(spread(out$uni$ew), 6)
out$nw_vw_lag6 <- nw(spread(out$uni$vw), 6)
# assignment of every row: plain R
grp <- function(x, n) { b <- quantile(x, (1:(n - 1)) / n, names = FALSE); 1 + rowSums(outer(x, b, ">")) }
out$cut_lower <- ave(d$price, d$month, FUN = function(x) grp(x, 5))
writeLines(toJSON(out, digits = NA, auto_unbox = TRUE), "portfolio_sort_R.json")
