# Hidden Markov models: depmixS4 (estimates, standard errors, smoothed
# probabilities) and HiddenMarkov (stationary start, Viterbi path) on R's
# discoveries, a simulated count series and weekly DAX returns.
#   Rscript tests/reference_parity/_fixtures/_generate_hmm.R
suppressMessages({library(depmixS4); library(HiddenMarkov); library(jsonlite)})
options(digits = 17)
set.seed(20261214)
disc <- as.numeric(discoveries)
s <- simulate(dthmm(NULL, matrix(c(.9, .1, 0, .1, .8, .1, 0, .3, .7), 3, byrow = TRUE),
                    c(1, 0, 0), "pois", list(lambda = c(3, 9, 20)),
                    discrete = TRUE), nsim = 250)
sim <- as.numeric(s$x)
dax <- as.numeric(EuStockMarkets[, "DAX"])
dax <- round(100 * diff(log(dax[seq(1, length(dax), by = 5)])), 8)
quiet <- function(e) { capture.output(r <- suppressWarnings(e)); r }
# Newton steps on numDeriv's extrapolated derivatives of a log likelihood: EM
# and BFGS stop where it is flat to about 1e-8, that is 1e-4 standard errors
# from the maximum
newton <- function(f, u, iter = 6) {
  opt <- list(eps = 1e-2, d = 5e-2, r = 5)
  for (i in 1:iter) {
    H <- numDeriv::hessian(f, u, method.args = opt)
    step <- as.numeric(solve(H, numDeriv::grad(f, u, method.args = opt)))
    u <- u - step
    if (max(abs(step)) < 1e-10) break
  }
  list(u = u, H = numDeriv::hessian(f, u, method.args = opt), last = max(abs(step)))
}
# depmix's own likelihood as a function of the free logits of its transition
# matrix and of its response parameters, polished; standard errors by the delta
# method from the extrapolated Hessian
polish_depmix <- function(m, k) {
  p <- getpars(m); i <- k + 1:(k * k); P <- matrix(p[i], k, byrow = TRUE)
  ref <- max.col(P); free <- P > 1e-8; free[cbind(1:k, ref)] <- FALSE
  resp <- p[-(1:(k + k * k))]
  nat <- function(u) {
    Z <- matrix(-Inf, k, k); Z[cbind(1:k, ref)] <- 0
    Z[free] <- u[seq_len(sum(free))]
    c(t(exp(Z) / rowSums(exp(Z))), u[-seq_len(sum(free))])
  }
  f <- function(u) as.numeric(logLik(setpars(m, c(p[1:k], nat(u)))))
  z <- newton(f, c(log(P / P[cbind(1:k, ref)])[free], resp))
  J <- numDeriv::jacobian(nat, z$u)
  list(model = setpars(m, c(p[1:k], nat(z$u))), loglik = f(z$u), last = z$last,
       se = sqrt(diag(J %*% solve(-z$H) %*% t(J))))
}
depfit <- function(y, k, family) {
  best <- NULL
  for (i in 1:30) {
    # EM never moves the initial distribution off a single state: start from
    # each of them in turn
    m <- depmix(y ~ 1, nstates = k, data = data.frame(y = y), family = family,
                instart = as.numeric(1:k == (i - 1) %% k + 1))
    f <- try(quiet(fit(m, emcontrol = em.control(tol = 1e-13, maxit = 20000,
                                                 crit = "relative"))), silent = TRUE)
    if (!inherits(f, "try-error") && (is.null(best) || logLik(f) > logLik(best)))
      best <- f
  }
  em <- as.numeric(logLik(best)); own <- standardError(best, fixed = NULL)
  z <- polish_depmix(best, k); best <- z$model
  resp <- sapply(1:k, function(j) unlist(best@response[[j]][[1]]@parameters))
  resp <- matrix(resp, ncol = k)
  o <- order(resp[1, ])
  p <- getpars(best)
  P <- matrix(p[k + 1:(k * k)], k, byrow = TRUE)[o, o]
  post <- forwardbackward(best)$gamma[, o]
  list(k = k, loglik = z$loglik, loglik_em = em, last_step = z$last, response = resp[, o, drop = FALSE],
       P = P, smoothed = post, se_depmix = own$se, se = c(rep(NA, k), z$se), order = o,
       df = freepars(best))
}
hm <- function(y, fit, dist) {  # stationary start, from the depmix estimates
  pm <- if (dist == "pois") list(lambda = exp(fit$response[1, ])) else
    list(mean = fit$response[1, ], sd = fit$response[2, ])
  stat <- function(P) { k <- nrow(P); solve(t(diag(k) - P + 1), rep(1, k)) }
  P <- pmax(fit$P, 1e-6); P <- P / rowSums(P)
  x <- dthmm(y, P, stat(P), dist, pm, discrete = dist == "pois", nonstat = FALSE)
  nll <- function(v) -logLik(dthmm(y, v$P, stat(v$P), dist, v$pm,
                                   discrete = dist == "pois", nonstat = FALSE))
  k <- nrow(P)
  unpack <- function(u) {
    Q <- matrix(0, k, k); Q[row(Q) != col(Q)] <- u[1:(k * (k - 1))]; Q <- exp(Q)
    r <- u[-(1:(k * (k - 1)))]
    list(P = Q / rowSums(Q), pm = if (dist == "pois") list(lambda = exp(r)) else
      list(mean = r[1:k], sd = exp(r[k + 1:k])))
  }
  Q <- log(P / diag(P)); u <- c(Q[row(Q) != col(Q)], if (dist == "pois")
    log(pm$lambda) else c(pm$mean, log(pm$sd)))
  r0 <- u[-(1:(k * (k - 1)))]
  for (i in 1:3) {
    op <- optim(u, function(u) nll(unpack(u)), method = "BFGS",
                control = list(reltol = 1e-15, maxit = 1000))
    u <- op$par
  }
  # a probability that BFGS sent to zero stays there; polish the others
  P <- unpack(u)$P; live <- c(P[row(P) != col(P)] > 1e-6, rep(TRUE, length(r0)))
  u[!live] <- -50
  g <- newton(function(w) {u[live] <- w; -nll(unpack(u))}, u[live])
  u[live] <- g$u
  v <- unpack(u)
  z <- dthmm(y, v$P, stat(v$P), dist, v$pm, discrete = dist == "pois",
             nonstat = FALSE)
  list(loglik = -nll(v), P = v$P, pm = v$pm, viterbi = Viterbi(z))
}
out <- list(versions = list(R = R.version.string,
                            depmixS4 = as.character(packageVersion("depmixS4")),
                            HiddenMarkov = as.character(packageVersion("HiddenMarkov"))),
            data = list(discoveries = disc, sim = sim, dax = dax))
a <- depfit(disc, 2, poisson()); b <- depfit(sim, 3, poisson())
d <- depfit(dax, 2, gaussian())
out$free <- list(discoveries = a, sim = b, dax = d)
out$stationary <- list(discoveries = hm(disc, a, "pois"), sim = hm(sim, b, "pois"),
                       dax = hm(dax, d, "norm"))
write_json(out, "tests/reference_parity/_fixtures/hmm_r.json", digits = NA,
           auto_unbox = TRUE)
