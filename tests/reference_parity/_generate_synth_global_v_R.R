#!/usr/bin/env Rscript
# Frozen R references for tests/reference_parity/test_synth_global_v_parity.py:
# sp.synth(v_search = "global") vs MSCMT::mscmt (Becker and Kloessner 2018),
# which looks for the global minimum over the predictor weights V with
# min(V) / max(V) >= 1e-8, the predictors divided by their standard deviation.
#
# The search is random, so each problem is solved from several seeds and the
# fit with the smallest loss is kept; the losses of all seeds are stored too.
# nG and waitgen are raised from 500 and 100, which leave weights off by 1e-5.
#
#   spec "six":  x1..x4 (pre-treatment means), y in periods 12 and 5; the main
#                fit and one placebo per donor, whose donor pool keeps the
#                treated unit.
#   spec "hull": x1 and x2 only. Units 2, 3, 4 and 12 lie inside the hull of
#                the others' predictors, where the weights that balance both
#                predictors exactly and fit y best are wanted: a strictly
#                convex programme, solved here with quadprog::solve.QP ("qp").
#                MSCMT returns weights that balance the predictors exactly as
#                well, but with a much larger loss for these four units, so
#                its answer is stored and only its balance is compared.
#
# MSCMT is GPL. It is run as a black box; its source was not consulted.
#
# Regenerate (after _generate_synth_global_v_data.py), from the repo root:
#   Rscript tests/reference_parity/_generate_synth_global_v_R.R

suppressPackageStartupMessages({library(jsonlite); library(MSCMT); library(quadprog)})
dir <- "tests/reference_parity/_fixtures"
df <- read.csv(file.path(dir, "synth_global_v.csv"))
units <- sort(unique(df$unit)); names <- as.character(units); T0 <- 12
Y <- sapply(units, function(i) df$y[df$unit == i][order(df$time[df$unit == i])])
colnames(Y) <- names; rownames(Y) <- 1970 + 1:nrow(Y)  # MSCMT reads years
avg <- function(v) sapply(units, function(i)
  mean(df[df$unit == i & df$time <= T0, v], na.rm = TRUE))
specs <- list(
  six  = rbind(avg("x1"), avg("x2"), avg("x3"), avg("x4"), Y[12, ], Y[5, ]),
  hull = rbind(avg("x1"), avg("x2")))

fit <- function(X, i) {
  K <- nrow(X); dat <- list(y = Y)
  for (k in 1:K) dat[[paste0("x", k)]] <- matrix(X[k, ], 1, dimnames = list("1971", names))
  tp <- matrix(1971, 2, K, dimnames = list(NULL, paste0("x", 1:K)))
  runs <- lapply(1:4, function(seed)
    mscmt(dat, treatment.identifier = names[i], controls.identifier = names[-i],
          times.dep = cbind(y = 1970 + c(1, T0)), times.pred = tp,
          agg.fns = rep("id", K), seed = seed, verbose = FALSE,
          outer.opar = list(nG = 10000, waitgen = 1000)))
  loss <- sapply(runs, function(r) as.numeric(r$loss.v))
  w <- setNames(rep(0, length(names)), names)
  best <- runs[[which.min(loss)]]$w; w[names(best)] <- best
  # exact balance, infeasible (an error) outside the hull
  s <- apply(X, 1, sd); D <- (X[, -i] - X[, i]) / s; E <- (Y[1:T0, -i] - Y[1:T0, i])
  J <- ncol(D)
  qp <- tryCatch(solve.QP(crossprod(E), rep(0, J), cbind(1, t(D), diag(J)),
                          c(1, rep(0, K), rep(0, J)), meq = K + 1),
                 error = function(e) NULL)
  w_qp <- if (!is.null(qp)) append(qp$solution, 0, i - 1)
  list(unit = units[i], loss = min(loss), losses = loss, w = unname(w),
       qp = if (!is.null(qp)) list(loss = mean((E %*% qp$solution)^2), w = w_qp))
}
out <- lapply(specs, function(X) lapply(seq_along(units), function(i) fit(X, i)))
out$meta <- list(R = R.version.string, MSCMT = as.character(packageVersion("MSCMT")),
                 quadprog = as.character(packageVersion("quadprog")),
                 seeds = 1:4)
write_json(out, file.path(dir, "synth_global_v_R.json"), digits = NA, auto_unbox = TRUE,
           pretty = TRUE)
for (s in names(specs)) for (r in out[[s]])
  cat(s, r$unit, sprintf("%.10f", sqrt(r$losses)), "| qp",
      if (is.null(r$qp)) NA else sqrt(r$qp$loss), "|",
      round(r$w, 4), "\n")
