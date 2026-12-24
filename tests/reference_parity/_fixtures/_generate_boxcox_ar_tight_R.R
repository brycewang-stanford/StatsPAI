# The profile likelihood of TSA::BoxCox.ar(method = "mle") run to its end, for
# test_book_dec08_spectral_parity.py. TSA fits ar(order.max = p, method = "mle"),
# whose search (arima0) stops early; the same AR(1) with a mean is fitted here by
# stats::arima with a tight criterion. TSA's profile is -n/2 log(var.pred) plus
# the Jacobian of the transformation.
#   Rscript tests/reference_parity/_fixtures/_generate_boxcox_ar_tight_R.R
# boxcox_ar_series.csv is _positive() of the test, 17 digits.
here <- "tests/reference_parity/_fixtures"
y <- read.csv(file.path(here, "boxcox_ar_series.csv"))$y
y <- y / (max(abs(y)) + 1)
ll <- function(l) {
  z <- if (l == 0) log(y) else (y^l - 1) / l
  f <- arima(z, order = c(1, 0, 0), method = "ML")
  for (e in c(1e-3, 1e-4, 1e-5))
    f <- arima(z, order = c(1, 0, 0), method = "ML", init = coef(f),
               optim.control = list(reltol = 1e-16, ndeps = rep(e, 2), maxit = 1000))
  -length(y) / 2 * log(f$sigma2) + (l - 1) * sum(log(y))
}
lambda <- c(-2, -1, 0, 1, 2)
write.csv(data.frame(lambda = lambda, loglik = sprintf("%.17g", sapply(lambda, ll))),
          file.path(here, "boxcox_ar_tight_R.csv"), row.names = FALSE, quote = FALSE)
