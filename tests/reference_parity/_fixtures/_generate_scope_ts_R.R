# Reference numbers for test_scope_timeseries_parity.py (R stats::arima, vars).
# Rscript _generate_scope_ts_R.R   (from this directory)
suppressMessages({library(jsonlite); library(numDeriv)})
d <- read.csv("scope_ts_data.csv")
spec <- list(ar1 = list(d$a, c(1, 0, 0)), arma11 = list(d$a, c(1, 0, 1)), ar2 = list(d$a, c(2, 0, 0)),
             nocons = list(d$a, c(1, 0, 1), mean = FALSE), exog = list(d$a, c(1, 0, 1), x = d$w),
             sarma = list(d$a, c(1, 0, 1), s = c(1, 0, 0), x = d$w),
             d1 = list(d$j, c(1, 1, 1)), airline = list(d$i, c(0, 1, 1), s = c(0, 1, 1)),
             d1exog = list(d$j, c(0, 1, 1), x = d$w))
out <- list(meta = list(R = R.version.string, vars = as.character(packageVersion("vars"))))
fits <- list()
for (m in names(spec)) for (method in c("ML", "CSS")) {
  q <- spec[[m]]
  a <- list(q[[1]], order = q[[2]], include.mean = is.null(q$mean), method = method,
            optim.control = list(reltol = 1e-15, maxit = 2000))
  if (!is.null(q$s)) a$seasonal <- list(order = q$s, period = 4)
  if (!is.null(q$x)) a$xreg <- cbind(w = q$x)
  f <- do.call(stats::arima, a)
  # standard errors: var.coef is optim's forward-difference Hessian; the same
  # objective differentiated by Richardson extrapolation is what is compared
  # optim stops 1e-5 standard errors from the maximum of that objective, so
  # two Newton steps on it finish the search.
  at <- function(b) do.call(stats::arima, c(a, list(fixed = b, transform.pars = FALSE)))
  obj <- function(b) -at(b)$loglik
  b <- coef(f)
  for (i in 1:2) {
    step <- solve(hessian(obj, b), grad(obj, b))
    if (all(is.finite(step)) && obj(b - step) <= obj(b) + 1e-9) b <- b - step
  }
  V <- solve(hessian(obj, b))
  g <- at(b)
  fits[[paste(m, method, sep = ".")]] <-
    list(names = names(coef(f)), b = unname(b), b_optim = unname(coef(f)), se = unname(sqrt(diag(V))),
         se_optim = unname(sqrt(diag(f$var.coef))), sigma2 = g$sigma2, ll = g$loglik)
}
out$arima <- fits
v <- list()
Y <- d[, c("y1", "y2", "y3")]
for (p in c(1, 2, 4)) for (type in c("const", "none", "both")) {
  f <- vars::VAR(Y, p = p, type = type)
  s <- lapply(summary(f)$varresult, function(z) z$coefficients)
  v[[paste(type, p, sep = ".")]] <-
    lapply(s, function(z) list(names = rownames(z), b = unname(z[, 1]), se = unname(z[, 2]), p = unname(z[, 4])))
}
out$var <- v
write(toJSON(out, digits = 17, na = "null"), "scope_ts_R.json")
