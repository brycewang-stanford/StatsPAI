# Exponentially tilted empirical likelihood of an overidentified linear IV
# model in R (momentfit and gmm): point estimates, the tilting vector and the
# implied probabilities, for the flat-prior mode of sp.betel.
suppressPackageStartupMessages({library(gmm); library(momentfit)})
set.seed(41)
n <- 120
z1 <- round(rnorm(n), 4); z2 <- round(rnorm(n), 4); x <- round(rnorm(n), 4)
u <- rt(n, 5); v <- rnorm(n)
d <- round(0.8 * z1 + 0.5 * z2 + 0.3 * x + 0.6 * u + v, 4)
y <- round(1 + 0.5 * d - 0.4 * x + u * (1 + 0.3 * abs(z1)), 4)
dat <- data.frame(y, d, x, z1, z2)
obj <- function(th, lam = FALSE) {
  # the definition, solved with optim: the third witness
  G <- cbind(1, x, z1, z2) * as.vector(y - cbind(1, x, d) %*% th)
  o <- optim(rep(0, 4), function(l) log(mean(exp(G %*% l))),
    function(l) { w <- exp(G %*% l); colSums(G * as.vector(w)) / sum(w) },
    method = "BFGS", control = list(reltol = 1e-16, maxit = 1000))
  w <- as.vector(exp(G %*% o$par)); p <- w / sum(w)
  if (lam) list(lambda = o$par, loglik = sum(log(p)), p = p) else sum(log(p))
}
m <- momentModel(y ~ x + d, ~ x + z1 + z2, data = dat, vcov = "MDS")
f <- gelFit(m, gelType = "ETEL", tControl = list(method = "BFGS",
  control = list(reltol = 1e-14, maxit = 2000)))
th <- unname(coef(f))
g2 <- gel(y ~ x + d, ~ x + z1 + z2, tet0 = th, type = "ETEL", data = dat)
at <- th + c(0.1, -0.05, 0.08)
out <- list(versions = list(R = R.version.string,
    momentfit = as.character(packageVersion("momentfit")), gmm = as.character(packageVersion("gmm"))),
  data = dat, theta_momentfit = th, theta_gmm = unname(coef(g2)),
  at_estimate = obj(th, TRUE), other_theta = at, at_other = obj(at, TRUE),
  probabilities_momentfit = as.vector(momentfit::getImpProb(f)$pt))
writeLines(jsonlite::toJSON(out, digits = 12, auto_unbox = TRUE, dataframe = "columns"), "betel_R.json")
