# Copula references: copula, QRM.   Writes copula_parity.json beside this file.
suppressMessages({library(copula); library(QRM); library(jsonlite)})
here <- dirname(sub("--file=", "", grep("--file=", commandArgs(), value = TRUE)))
n <- function(v) as.numeric(unlist(v))
out <- list()
pts2 <- rbind(c(.2, .7), c(.05, .03), c(.9, .95), c(.5, .5))
pts3 <- cbind(pts2, c(.4, .1, .85, .5))
out$pts2 <- pts2; out$pts3 <- pts3
P <- c(.5, .3, -.2)
cops <- function(d) list(
  gaussian = if (d == 2) normalCopula(.5) else normalCopula(P, 3, "un"),
  t = if (d == 2) tCopula(.5, df = 4) else tCopula(P, 3, "un", df = 4),
  clayton = claytonCopula(1.8, d), gumbel = gumbelCopula(1.7, d),
  frank = frankCopula(4.5, d), joe = joeCopula(2.2, d))
for (d in 2:3) {
  pts <- if (d == 2) pts2 else pts3
  out[[paste0("law", d)]] <- lapply(cops(d), function(o) {
    el <- is(o, "ellipCopula")
    r <- list(pdf = n(dCopula(pts, o)))
    if (!(el && d == 3)) r$cdf <- n(pCopula(pts, o))
    if (d == 2) { r$tau <- tau(o); r$tail <- n(lambda(o)) }
    r
  })
}
set.seed(4)
one <- function(o, m) { u <- rCopula(m, o); round(cbind(qnorm(u[, 1]), qexp(u[, 2])), 8) }
fits <- list()
data <- list(gaussian = normalCopula(.5), t = tCopula(.4, df = 4),
             clayton = claytonCopula(1.5), gumbel = gumbelCopula(1.8),
             frank = frankCopula(4), joe = joeCopula(2))
ctl <- list(reltol = 1e-15, maxit = 2000)
for (k in names(data)) {
  x <- one(data[[k]], 250); U <- pobs(x)
  r <- list(x = x)
  for (m in c("mpl", "itau")) {
    # the variance of "itau" is computed from the data as given: pass ranks.
    # BFGS: the default L-BFGS-B stops 0.1 below the Clayton maximum
    f <- fitCopula(data[[k]], U, method = m, optim.method = "BFGS",
                   optim.control = if (m == "itau") list() else ctl,
                   estimate.variance = k != "t" || m == "mpl")
    r[[m]] <- list(est = n(coef(f)), se = n(sqrt(diag(as.matrix(f@var.est)))),
                   loglik = if (m == "mpl") n(logLik(f)) else NULL)
  }
  fits[[k]] <- r
}
out$fits <- fits
u <- rCopula(250, gumbelCopula(1.8)); u <- round(u, 8)
f <- fitCopula(gumbelCopula(1.5), u, method = "ml", optim.control = ctl)
out$ml <- list(u = u, est = n(coef(f)), se = n(sqrt(f@var.est)), loglik = n(logLik(f)))
X3 <- round(qnorm(rCopula(200, tCopula(P, 3, "un", df = 5))), 8)
f <- fitCopula(normalCopula(dim = 3, dispstr = "un"), pobs(X3), method = "mpl",
               optim.control = ctl)
q <- QRM::fit.tcopula(apply(X3, 2, QRM::edf, adjust = 1), method = "Kendall")
out$tri <- list(x = X3, gaussian = n(coef(f)), loglik = n(logLik(f)),
                qrm_P = n(q$P[upper.tri(q$P)]), qrm_nu = n(q$nu))
# mixture of a Clayton and a Gumbel copula, both components interior
mix <- mixCopula(list(claytonCopula(4), gumbelCopula(2)), c(.4, .6))
um <- round(rCopula(400, mix), 8)
f <- fitCopula(mixCopula(list(claytonCopula(2), gumbelCopula(1.5)), c(.5, .5)),
               um, method = "ml", optim.control = list(factr = 10))
out$mix <- list(u = um, est = n(coef(f)), loglik = n(logLik(f)))
out$versions <- sapply(c("copula", "QRM"), function(k) as.character(packageVersion(k)))
write_json(out, file.path(here, "copula_parity.json"), digits = 14, auto_unbox = TRUE)
