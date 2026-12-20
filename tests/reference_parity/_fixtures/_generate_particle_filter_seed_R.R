#!/usr/bin/env Rscript
# pomp side of the sp.particle_filter seed study: pomp::pfilter, 600 runs,
# 500 particles. Plan and margins: test_particle_filter_pomp_equivalence.py
# (written before either side was run). pomp is GPL: run as a black box.
# The filtered mean, SD and 2.5 / 97.5 percent points are those of the
# weighted particles pomp saves before resampling.
#
#   R_LIBS=~/.statspai-rlib-pc-bayes2 \
#     Rscript tests/reference_parity/_fixtures/_generate_particle_filter_seed_R.R
suppressMessages({library(pomp); library(jsonlite)})
here <- "tests/reference_parity/_fixtures"
des <- fromJSON(file.path(here, "particle_filter_design.json"))
K <- 600; NP <- 500
model <- function(d, kind) {
  se <- d$se
  step <- if (kind == "gauss") function(x, ...) c(x = x + rnorm(1, 0, d$process_sd)) else
    function(x, ...) c(x = 0.9 * x + 0.5 * sin(x) + rnorm(1, 0, 0.3))
  dens <- if (kind == "gauss") function(y, x, s, ..., log) dnorm(y, x, s, log = log) else
    function(y, x, s, ..., log) { l <- dt((y - x) / s, 4, log = TRUE) - base::log(s)
                                  if (log) l else exp(l) }
  init <- if (kind == "gauss") function(...) c(x = rnorm(1, d$prior_mean, sqrt(d$prior_var))) else
    function(...) c(x = rlnorm(1, -0.5, 0.5))
  pomp(data = data.frame(t = seq_along(d$y), y = d$y), times = "t", t0 = 0,
       rinit = init, rprocess = discrete_time(step, delta.t = 1), dmeasure = dens,
       covar = covariate_table(t = c(0, seq_along(d$y)), s = c(se[1], se), times = "t",
                               order = "constant"),
       statenames = "x")
}
wq <- function(x, w, p) { o <- order(x); x[o][which(cumsum(w[o]) >= p)[1]] }
one <- function(m) {
  f <- pfilter(m, Np = NP, save.states = "prediction")
  st <- saved_states(f, format = "list")
  z <- mapply(function(x, lw) {
    x <- as.numeric(x); w <- exp(lw - max(lw)); w <- w / sum(w); mu <- sum(w * x)
    c(mu, sqrt(sum(w * (x - mu)^2)), wq(x, w, 0.025), wq(x, w, 0.975))
  }, st$states, st$weights)
  list(z = z, ll = logLik(f))
}
out <- list(versions = list(R = R.version.string, pomp = as.character(packageVersion("pomp"))),
            runs = K, particles = NP)
for (kind in c("gauss", "nonlin")) {
  m <- model(des[[kind]], kind)
  runs <- lapply(1000 + 100000 * (1:K), function(s) { set.seed(s); one(m) })
  arr <- simplify2array(lapply(runs, `[[`, "z"))  # 4 x T x K
  o <- list(loglik = sapply(runs, `[[`, "ll"))
  for (i in 1:4) o[[c("mean", "sd", "lower", "upper")[i]]] <-
    list(rowMeans(arr[i, , ]), apply(arr[i, , ], 1, sd))
  out[[kind]] <- o
  cat(kind, "done\n")
}
write_json(out, file.path(here, "particle_filter_seed_R.json"), digits = I(15), auto_unbox = TRUE)
