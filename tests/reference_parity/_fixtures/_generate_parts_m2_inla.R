# R-INLA at fixed hyperparameters and on a finer grid, for the models of
# _generate_inla.R.  Run in this folder: Rscript _generate_parts_m2_inla.R
# INLA is not on CRAN: https://inla.r-inla-download.org/R/stable
#
# `tolerance` is left at its default: with tolerance = 1e-8 the program stops
# its optimiser far from the mode (precision of model A 51.5 instead of 5.4),
# and tolerance.step = 1e-12 leaves the latent field several sds off.
# By default the program also adds 1e-4 to the diagonal of an intrinsic
# precision (`diagonal`); 1e-8 here, which closes a gap of 6e-4 in the marginal
# likelihood of model B. fast = FALSE, npoints = 21, step.len and stencil change nothing below 1e-4.
src <- readLines("_generate_inla.R")
eval(parse(text = src[1:(grep("^out <- ", src) - 1)]))  # data, priors, jobs
eps <- 1e-8
fx <- function(t) list(prec = list(initial = t, fixed = TRUE))
fixed <- list(
  A = function(t) y ~ x + f(g, model = "iid", hyper = fx(t[1])),
  B = function(t) y ~ x + f(g, model = "rw2", diagonal = eps, hyper = fx(t[1])),
  D = function(t) y ~ x + f(g, model = "besag", graph = W, diagonal = eps, hyper = fx(t[1])) +
    f(h, model = "iid", hyper = fx(t[2])),
  E = function(t) y ~ x + f(g, model = "rw1", scale.model = TRUE, diagonal = eps,
                                hyper = fx(t[2])))
at <- list(A = list(1.5, 0.5), B = list(3, 5), D = list(c(1.2, 2.5), c(2.5, 1.5)),
           E = list(c(1.5, 2), c(2.5, 1)))
cols <- c("mean", "sd", "0.025quant", "0.5quant", "0.975quant")
loose <- list(A = jobs$A[[1]],
  B = y ~ x + f(g, model = "rw2", diagonal = eps, hyper = lg(1, 0.01)),
  D = y ~ x + f(g, model = "besag", graph = W, diagonal = eps, hyper = lg(1, 0.05)) +
    f(h, model = "iid", hyper = lg(1, 0.05)),
  E = y ~ x + f(g, model = "rw1", scale.model = TRUE, diagonal = eps, hyper = pc(1, 0.05)))
go <- function(nm, st, ci, t = NULL) {
  j <- jobs[[nm]]; d <- j[[2]]
  a <- list(if (is.null(t)) loose[[nm]] else fixed[[nm]](t), data = d, family = j[[3]],
    inla.mode = "classic", control.inla = c(list(strategy = st), ci),
    control.fixed = list(prec = 1e-3, prec.intercept = 1e-3), num.threads = 1)
  if (j[[4]] == "E") a$E <- d$e
  if (j[[4]] == "N") a$Ntrials <- d$e
  if (nm == "E") a$control.family <- list(hyper = list(theta =
    if (is.null(t)) list(prior = "loggamma", param = c(1, 0.1))
    else list(initial = t[1], fixed = TRUE)))
  r <- do.call(inla, a)
  field <- rbind(as.matrix(r$summary.fixed[, cols]),
    do.call(rbind, lapply(r$summary.random, function(z) as.matrix(z[, cols]))))
  list(theta = t, field = unname(field), mlik = r$mlik[1, 1])
}
out <- list(versions = list(R = R.version.string, INLA = as.character(packageVersion("INLA"))))
for (nm in names(at)) {
  for (st in c("gaussian", "simplified.laplace", "laplace"))
    out[[nm]][[st]] <- lapply(at[[nm]], function(t) go(nm, st, list(), t))
  out[[nm]]$fine <- go(nm, "laplace",
    list(int.strategy = "grid", dz = 0.15, diff.logdens = 15))
}
writeLines(jsonlite::toJSON(out, digits = 14, auto_unbox = TRUE, null = "null"),
           "parts_m2_inla_R.json")
