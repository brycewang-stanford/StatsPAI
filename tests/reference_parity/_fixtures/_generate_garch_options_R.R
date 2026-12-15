# Regenerates garch_options_R.csv: variance regressors entering additively,
# rugarch::ugarchspec(variance.model = list(external.regressors = )).
# Data: mgarch_data.csv (see _generate_mgarch_data.py); the regressor is
# w = exp(-x / 2), positive, because rugarch bounds its coefficient at zero.
# Run from this directory:  Rscript _generate_garch_options_R.R
suppressMessages(library(rugarch))
d <- read.csv("mgarch_data.csv")
w <- matrix(exp(-d$x / 2), ncol = 1)
out <- list()
add <- function(case, kind, name, value) {
  out[[length(out) + 1]] <<- data.frame(
    case = case, kind = kind, name = name,
    value = formatC(value, digits = 17, format = "g"))
}
run <- function(case, model, dist) {
  spec <- ugarchspec(
    variance.model = list(model = model, garchOrder = c(1, 1),
                          external.regressors = w),
    mean.model = list(armaOrder = c(0, 0)), distribution.model = dist)
  fit <- ugarchfit(spec, d$r1, solver = "solnp",
                   solver.control = list(tol = 1e-12, delta = 1e-9, trace = 0))
  add(case, "ll", "ll", likelihood(fit))
  b <- coef(fit)
  se <- sqrt(diag(vcov(fit)))
  # the sandwich from rugarch's own scores and Hessian. Its printed robust
  # covariance, vcov(fit, robust = TRUE), replaces S'S by a Newey-West sum
  # with floor(1.2 T^(1/3)) lags, which sp.garch does not.
  V <- vcov(fit)
  rob <- sqrt(diag(V %*% crossprod(fit@fit$scores) %*% V))
  for (i in seq_along(b)) {
    add(case, "b", names(b)[i], b[i])
    add(case, "se", names(b)[i], se[i])
    add(case, "se_sandwich", names(b)[i], rob[i])
  }
  s <- as.numeric(sigma(fit))
  for (t in c(1, 2, 3, 400, 800)) add(case, "sigma", t, s[t])
  fc <- ugarchforecast(fit, n.ahead = 3, external.forecasts =
    list(vregfor = matrix(c(0.5, 1, 2), ncol = 1)))
  for (h in 1:3) add(case, "forecast_sigma", h, as.numeric(sigma(fc))[h])
}
run("sgarch_x", "sGARCH", "norm")
run("sgarch_t_x", "sGARCH", "std")
add("version", "version", paste0("rugarch ", packageVersion("rugarch")), 1)
add("version", "version", paste0("R ", getRversion()), 1)
write.csv(do.call(rbind, out), "garch_options_R.csv", row.names = FALSE,
          quote = FALSE)
