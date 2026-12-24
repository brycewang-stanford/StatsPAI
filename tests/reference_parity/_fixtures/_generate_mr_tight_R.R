#!/usr/bin/env Rscript
# mr.raps 0.4.3 (robust, over-dispersed) and GRAPPLE 0.2.2 (317e837) with the
# numerical routines they call run to convergence, for
# test_mr_R_parity.py and test_misc_sens_R_parity.py.
#
# Both packages are black boxes (GPL): their source is not read. Neither has a
# tolerance argument, so the stats functions they look up (integrate, uniroot,
# optimize, optim) are shadowed by versions that call the stock ones with tight
# tolerances. For mr.raps the import environment is changed, for GRAPPLE's
# estimator file (sourced as in _generate_grapple_R.R, GRAPPLE_SRC = a local
# copy) the global environment.
#   Rscript tests/reference_parity/_fixtures/_generate_mr_tight_R.R
suppressPackageStartupMessages({ library(mr.raps); library(jsonlite) })
here <- "tests/reference_parity/_fixtures"
d <- read.csv(file.path(here, "mr_ldl.csv"))

tight <- list(
  # split at the kinks of the losses, so that every piece is smooth
  integrate = function(f, lower, upper, ...) {
    cuts <- c(-4.685, -1.345, 0, 1.345, 4.685)
    a <- c(max(lower, -40), cuts[cuts > lower & cuts < upper], min(upper, 40))
    v <- sum(vapply(seq_len(length(a) - 1), function(i)
      stats::integrate(f, a[i], a[i + 1], rel.tol = 1e-13, abs.tol = 1e-16,
                       subdivisions = 2000L, stop.on.error = FALSE)$value, 0))
    list(value = v)
  },
  uniroot = function(f, interval, ..., lower = min(interval), upper = max(interval),
                     tol, extendInt = "no")
    stats::uniroot(f, lower = lower, upper = upper, ..., tol = 1e-16, maxiter = 10000,
                   extendInt = extendInt),
  optimize = function(f, interval, ..., tol) stats::optimize(f, interval, ..., tol = 1e-12),
  optim = function(par, fn, gr = NULL, ..., method = "BFGS", lower = -Inf, upper = Inf,
                   control = list(), hessian = FALSE) {
    r <- stats::optim(par, fn, gr, ..., method = method, lower = lower, upper = upper,
                      control = control, hessian = hessian)
    if (length(par) == 1) {
      # one parameter: bisect the (numerical) derivative of the same objective
      h <- 1e-4 * max(abs(r$par), 1e-3)
      g <- function(p) (fn(p - 2 * h, ...) - 8 * fn(p - h, ...) + 8 * fn(p + h, ...) -
                          fn(p + 2 * h, ...)) / (12 * h)
      w <- 20 * h
      if (g(r$par - w) * g(r$par + w) < 0) {
        r$par <- stats::uniroot(g, c(r$par - w, r$par + w), tol = 1e-15)$root
        r$value <- fn(r$par, ...)
      }
    }
    r
  })

calls <- character(0)
note <- function(nm, f) { force(nm); force(f); function(...) { calls <<- union(calls, nm); f(...) } }
imp <- parent.env(asNamespace("mr.raps"))
for (nm in names(tight)) if (exists(nm, envir = imp, inherits = FALSE)) {
  unlockBinding(nm, imp); assign(nm, note(nm, tight[[nm]]), envir = imp)
}
out <- list()
for (l in c("huber", "tukey")) {
  r <- suppressWarnings(mr.raps.overdispersed.robust(
    d$bx, d$by, d$bxse, d$byse, loss.function = l, k = c(huber = 1.345, tukey = 4.685)[[l]]))
  out$raps[[l]] <- list(est = r$beta.hat, se = r$beta.se, tau2 = r$tau2.hat, tau2_se = r$tau2.se)
}
out$raps_calls <- calls; calls <- character(0)

gsrc <- Sys.getenv("GRAPPLE_SRC", "")
if (!nzchar(gsrc)) {
  gsrc <- tempfile(fileext = ".R")
  download.file(paste0("https://raw.githubusercontent.com/jingshuw/GRAPPLE/",
    "317e837340a29129c52c9d9b22f5f8bae72e27d0/R/mr_fun_general.R"), gsrc, quiet = TRUE)
}
source(gsrc)
for (nm in names(tight)) assign(nm, note(nm, tight[[nm]]), envir = globalenv())
gd <- data.frame(SNP = paste0("v", seq_len(nrow(d))), gamma_exp1 = d$bx,
                 se_exp1 = d$bxse, gamma_out1 = d$by, se_out1 = d$byse)
for (l in c("tukey", "huber", "l2")) {
  g <- suppressWarnings(grappleRobustEst(gd, loss.function = l, diagnosis = FALSE,
                                         plot.it = FALSE))
  out$grapple[[l]] <- list(beta = unname(g$beta.hat), tau2 = g$tau2.hat,
                           se = sqrt(unname(g$beta.var)), tau2_se = g$tau2.se)
}
out$grapple_calls <- calls
out$versions <- list(R = R.version.string, mr.raps = as.character(packageVersion("mr.raps")),
                     GRAPPLE = "0.2.2 (317e837)")
write_json(out, file.path(here, "mr_tight_R.json"), digits = NA, auto_unbox = TRUE, pretty = TRUE)
cat("wrote mr_tight_R.json\n")
