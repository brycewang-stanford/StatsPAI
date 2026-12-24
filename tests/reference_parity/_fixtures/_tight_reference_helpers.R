# Rerun an R reference with a tight optimiser or root finder.
#
# Many R functions call optim() / nlminb() / uniroot() at the default
# tolerance and offer no argument to change it. The helpers below put a tight
# version of the numerical routine in the scope of the package, so that the
# package's own objective and own post-processing run unchanged and only the
# stopping rule (and the step of the numerical derivatives) differs.
suppressMessages(library(numDeriv))
.optim <- stats::optim
.uniroot <- stats::uniroot

tight_uniroot <- function(f, interval, ..., tol = NULL, maxiter = NULL)
  .uniroot(f, interval, ..., tol = 1e-15, maxiter = 1e5)

# Gradient and Hessian of fn at par by Richardson extrapolation in the
# coordinates z, par + B z. numDeriv's own steps are relative to the
# parameter, which drowns the derivatives in rounding error when a parameter
# is near zero or the parameters are nearly collinear.
derivs <- function(fn, par, B) {
  g <- function(z) fn(par + drop(B %*% z))
  zero <- 0 * par
  for (eps in c(0.4, 0.1, 0.02)) {
    args <- list(eps = eps, zero.tol = 1, r = 6)
    # a step out of the domain is an error in numDeriv: try a shorter one
    gz <- tryCatch(numDeriv::grad(g, zero, method.args = args), error = function(e) NA)
    hz <- tryCatch(numDeriv::hessian(g, zero, method.args = args), error = function(e) NA)
    if (all(is.finite(gz)) && all(is.finite(hz))) break
  }
  if (!all(is.finite(gz)) || !all(is.finite(hz)))
    return(list(grad = NA * zero, hess = matrix(NA_real_, length(par), length(par))))
  Bi <- solve(B)
  h <- t(Bi) %*% hz %*% Bi
  list(grad = drop(t(Bi) %*% gz), hess = (h + t(h)) / 2)
}

# Coordinates in which the Hessian is close to the identity.
whiten <- function(fn, par) {
  h <- diag(as.matrix(numDeriv::hessian(fn, par)))
  s <- 1 / sqrt(abs(h))
  s[!is.finite(s)] <- 1e-3 * (1 + abs(par[!is.finite(s)]))
  B <- diag(s, length(s))
  h <- derivs(fn, par, B)$hess
  if (!all(is.finite(h))) return(B / 50)
  tryCatch(t(chol(solve(h))), error = function(e) B)
}

# Newton steps from where the optimiser stopped.
polish <- function(par, fn, steps = 12) {
  B <- whiten(fn, par)
  for (i in seq_len(steps)) {
    d <- derivs(fn, par, B)
    if (any(!is.finite(d$grad)) || any(!is.finite(d$hess))) break
    step <- tryCatch(solve(d$hess, d$grad), error = function(e) NULL)
    if (is.null(step)) break
    new <- par - step
    if (!isTRUE(fn(new) <= fn(par) + 1e-9 * (1 + abs(fn(par))))) break
    par <- new
    if (max(abs(solve(B, step))) < 1e-10) break
  }
  par
}

tight_optim <- function(par, fn, gr = NULL, ..., method = "Nelder-Mead", lower = -Inf,
                        upper = Inf, control = list(), hessian = FALSE) {
  sign <- if (!is.null(control$fnscale) && control$fnscale < 0) -1 else 1
  res <- .optim(par, fn, gr, ..., method = method[1], lower = lower,
                      upper = upper, control = control, hessian = FALSE)
  nm <- names(res$par)
  obj <- function(p) { names(p) <- nm; sign * fn(p, ...) }
  new <- polish(as.numeric(res$par), obj)
  if (all(new > lower) && all(new < upper)) res$par[] <- new
  p <- as.numeric(res$par)
  res$value <- sign * obj(p)
  res$convergence <- 0
  if (hessian) {
    res$hessian <- sign * derivs(obj, p, whiten(obj, p))$hess
    dimnames(res$hessian) <- list(nm, nm)
  }
  res
}

# Replace routines in the namespace imports of a package.
tighten <- function(pkg, ...) {
  new <- list(...)
  imports <- parent.env(asNamespace(pkg))
  for (k in names(new)) {
    if (exists(k, envir = imports, inherits = FALSE)) {
      unlockBinding(k, imports)
      assign(k, new[[k]], envir = imports)
    } else {
      # a package without the import finds the routine on the search path
      assign(k, new[[k]], envir = globalenv())
    }
  }
}

# Replace a routine in package stats itself, for code that calls stats::optim().
tighten_stats <- function(...) {
  new <- list(...)
  for (k in names(new)) for (env in list(asNamespace("stats"), as.environment("package:stats"))) {
    unlockBinding(k, env)
    assign(k, new[[k]], envir = env)
  }
}

# The same for one function (needed for functions of package stats).
with_routines <- function(f, ...) {
  environment(f) <- list2env(list(...), parent = environment(f))
  f
}
