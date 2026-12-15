# Posterior marginals from R-INLA for five latent Gaussian models.
# Run in this folder: Rscript _generate_inla.R  (after _generate_inla_data.py)
# INLA is not on CRAN: https://inla.r-inla-download.org/R/stable
suppressPackageStartupMessages(library(INLA))
d0 <- read.csv("inla_data.csv")
part <- function(m) d0[d0$model == m, ]
lg <- function(a, b) list(prec = list(prior = "loggamma", param = c(a, b)))
pc <- function(u, a) list(prec = list(prior = "pc.prec", param = c(u, a)))
lat <- function(i) {                      # rook neighbours on the 6 x 6 lattice
  r <- (i - 1) %/% 6; c <- (i - 1) %% 6; o <- c()
  if (r > 0) o <- c(o, i - 6); if (r < 5) o <- c(o, i + 6)
  if (c > 0) o <- c(o, i - 1); if (c < 5) o <- c(o, i + 1); sort(o) }
W <- matrix(0, 36, 36); for (i in 1:36) W[i, lat(i)] <- 1
run <- function(f, d, fam, st, ...) inla(f, data = d, family = fam, inla.mode = "classic",
  control.inla = list(strategy = st, int.strategy = "grid", dz = 0.3, diff.logdens = 11),
  control.fixed = list(prec = 1e-3, prec.intercept = 1e-3), num.threads = 1, ...)
d4 <- part("D"); d4$h <- d4$g
jobs <- list(
 A = list(y ~ x + f(g, model = "iid", hyper = pc(1, 0.05)), part("A"), "poisson", "E"),
 B = list(y ~ x + f(g, model = "rw2", hyper = lg(1, 0.01)), part("B"), "binomial", "N"),
 C = list(y ~ x + f(g, model = "ar1", hyper = pc(1, 0.05)), part("C"), "gaussian", ""),
 D = list(y ~ x + f(g, model = "besag", graph = W, hyper = lg(1, 0.05)) +
            f(h, model = "iid", hyper = lg(1, 0.05)), d4, "poisson", "E"),
 E = list(y ~ x + f(g, model = "rw1", scale.model = TRUE, hyper = pc(1, 0.05)), part("E"),
          "nbinomial", ""))
out <- list(versions = list(R = R.version.string, INLA = as.character(packageVersion("INLA"))))
cols <- c("mean", "sd", "0.025quant", "0.5quant", "0.975quant")
for (nm in names(jobs)) for (st in c("simplified.laplace", "laplace")) {
  j <- jobs[[nm]]; d <- j[[2]]
  if (nm == "C" && st == "laplace") next  # the same for a gaussian outcome
  a <- list(j[[1]], d, j[[3]], st)
  if (j[[4]] == "E") a$E <- d$e
  if (j[[4]] == "N") a$Ntrials <- d$e
  if (j[[3]] == "nbinomial") a$control.family <-
    list(hyper = list(theta = list(prior = "loggamma", param = c(1, 0.1))))
  if (j[[3]] == "gaussian") a$control.family <-
    list(hyper = list(prec = list(prior = "loggamma", param = c(1, 0.01))))
  r <- do.call(run, a)
  out[[nm]][[st]] <- list(fixed = unname(as.matrix(r$summary.fixed[, cols])),
    hyper = unname(as.matrix(r$summary.hyperpar[, cols])),
    hyper_names = rownames(r$summary.hyperpar),
    random = lapply(unname(r$summary.random), function(z) unname(as.matrix(z[, cols]))),
    mlik = r$mlik[1, 1])
}
writeLines(jsonlite::toJSON(out, digits = 10, auto_unbox = TRUE), "inla_R.json")
