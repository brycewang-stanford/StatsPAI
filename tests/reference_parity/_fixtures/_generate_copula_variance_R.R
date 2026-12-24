# Variances of copula::fitCopula at converged estimates, for sp.copula_fit
# with vce = "model".  Run from the repository root:
#   Rscript tests/reference_parity/_fixtures/_generate_copula_variance_R.R
# Requires copula, cubature, numDeriv, jsonlite. Writes copula_variance_R.json.
suppressMessages({library(copula); library(jsonlite)})
here <- "tests/reference_parity/_fixtures"
source(file.path(here, "_tight_reference_helpers.R"))
tighten("copula", optim = tight_optim)
C <- fromJSON(file.path(here, "copula_parity.json"))
n <- function(v) as.numeric(unlist(v))
fit <- function(cop, U, m, start = NULL) {
  f <- suppressWarnings(fitCopula(cop, U, method = m, start = start, estimate.variance = TRUE))
  list(est = n(f@estimate), vcov = unname(as.matrix(f@var.est)))
}
two <- list(gaussian = normalCopula(.5), t = tCopula(.4, df = 4), clayton = claytonCopula(1.5),
            gumbel = gumbelCopula(1.8), frank = frankCopula(4), joe = joeCopula(2))
methods <- function(k) c("mpl", if (k != "t") "itau"[k != "joe"], if (!k %in% c("t", "joe")) "irho")
out <- list(two = list(), three = list())
for (k in names(two)) {
  U <- pobs(C$fits[[k]]$x)
  for (m in methods(k)) out$two[[k]][[m]] <- fit(two[[k]], U, m, if (m == "mpl") n(C$fits[[k]]$mpl$est))
}
U <- pobs(C$tri$x)
for (m in c("mpl", "itau", "irho"))
  out$three$gaussian[[m]] <- fit(normalCopula(c(.5, .1, -.3), 3, "un"), U, m, if (m == "mpl") n(C$tri$gaussian))
three <- list(clayton = claytonCopula(1.2, 3), gumbel = gumbelCopula(1.4, 3), frank = frankCopula(2, 3))
for (k in names(three)) {
  set.seed(9)
  x <- round(qnorm(rCopula(200, three[[k]])), 8)
  out$three[[k]] <- list(x = x)
  for (m in c("mpl", "itau"))
    out$three[[k]][[m]] <- fit(three[[k]], pobs(x), m, if (m == "mpl") n(three[[k]]@parameters))
}
# Two defects of the package, shown with its own functions.
# (1) the slope it divides by for Frank and "itau" is not the derivative of tau()
at <- function(k, d, est) { th <- out[[d]][[k]]$itau$est
  c(used = copula:::dTau(setTheta(est, th)),
    derivative = numDeriv::grad(function(t) tau(setTheta(est, t)), th)) }
out$frank_tau_slope <- list(two = as.list(at("frank", "two", frankCopula(4))),
                            three = as.list(at("frank", "three", frankCopula(2))))
# (2) rho() of the Clayton and Gumbel copulas is not 12 * integral of C - 3
true_rho <- function(k) 12 * cubature::hcubature(function(x) matrix(pCopula(t(x), k), 1),
  c(0, 0), c(1, 1), tol = 1e-10, vectorInterface = TRUE)$integral - 3
out$rho <- lapply(c(clayton = "clayton", gumbel = "gumbel", frank = "frank"), function(k) {
  cop <- setTheta(two[[k]], out$two[[k]]$irho$est)
  list(rho = rho(cop), integral = true_rho(cop), slope = copula:::dRho(cop))
})
out$versions <- list(R = R.version.string, copula = as.character(packageVersion("copula")))
write(toJSON(out, digits = I(17), auto_unbox = TRUE, pretty = TRUE),
      file.path(here, "copula_variance_R.json"))
