#!/usr/bin/env Rscript
# Reference numbers for sp.rd_interference(neighbors=...), the network
# boundary estimator of Dal Torrione, Arduini and Forastiere (2024), from
# the authors' CRAN package rddinterf 0.1.0 (MIT).
#
# Two networks are simulated here and written to CSV / JSON first; every fit
# below reads the data back from those files, so R and Python use the same
# bytes:
#   A: a ring (i - 1, i + 1) plus random chords, degrees 2 to 7, outcome
#      with own, one-treated and count spillovers and network-correlated
#      noise;
#   B: a ring lattice (i +- 1, i +- 2), every unit has 4 neighbours, so
#      fractions of treated neighbours are whole counts.
#
# For each robust fit the script also computes, by plain matrix algebra
# independent of rddinterf's code, the network quadratic form of the
# bias-corrected estimator's linear weights, sum_ij w_i w_j W_ij e_i e_j with
# e the side's q-order residual. rddinterf's own-side variance terms are
# exactly this; its cross-side terms pair Cov(a_r, c_l) with B_r and
# Cov(c_r, a_l) with B_l (the other way round from the quadratic form).
# StatsPAI's default bc_covariance='exact' is checked against the
# quadratic form, and bc_covariance='rddinterf' against rddinterf.
#
#   R_LIBS=~/.statspai-rlib-pc-rd Rscript \
#     tests/reference_parity/_fixtures/_generate_rd_interference_rddinterf_R.R
suppressPackageStartupMessages({ library(rddinterf); library(jsonlite) })
.a <- commandArgs(trailingOnly = FALSE)
.f <- sub("^--file=", "", .a[grep("^--file=", .a)])
HERE <- if (length(.f)) dirname(normalizePath(.f[1])) else "."

# ---------------------------------------------------------------- data ----
make_W <- function(nb, n) {
  W <- diag(n)
  for (i in seq_len(n)) W[i, nb[[i]]] <- 1
  (W + t(W) > 0) * 1
}
write_net <- function(tag, x, y, nb) {
  df <- data.frame(x = sprintf("%.17g", x), y = sprintf("%.17g", y))
  write.csv(df, file.path(HERE, paste0("rd_interference_", tag, ".csv")),
            row.names = FALSE, quote = FALSE)
  writeLines(toJSON(lapply(nb, function(v) as.integer(v - 1L))),
             file.path(HERE, paste0("rd_interference_", tag, "_neighbors.json")))
}
set.seed(20261222)
nA <- 600
xA <- runif(nA, -1, 1)
nbA <- lapply(seq_len(nA), function(i) c(if (i == 1) nA else i - 1L, if (i == nA) 1L else i + 1L))
for (i in seq_len(nA)) if (runif(1) < 0.45) {
  j <- sample(setdiff(seq_len(nA), c(i, nbA[[i]])), 1)
  nbA[[i]] <- c(nbA[[i]], j); nbA[[j]] <- c(nbA[[j]], i)
}
nbA <- lapply(nbA, function(v) sort(unique(v)))
dA <- as.integer(xA >= 0)
eA <- rnorm(nA, sd = 0.25)
eA <- eA + 0.5 * vapply(nbA, function(j) mean(eA[j]), numeric(1))
yA <- 1 + dA + 0.4 * vapply(nbA, function(j) any(dA[j] == 1), logical(1)) +
  0.15 * vapply(nbA, function(j) sum(dA[j]), numeric(1)) + 0.5 * xA - 0.3 * xA^2 + eA
write_net("A", xA, yA, nbA)

nB <- 500
xB <- runif(nB, -1, 1)
nbB <- lapply(seq_len(nB), function(i) sort(((i - 1L + c(-2L, -1L, 1L, 2L)) %% nB) + 1L))
dB <- as.integer(xB >= 0)
eB <- rnorm(nB, sd = 0.25)
eB <- eB + 0.5 * vapply(nbB, function(j) mean(eB[j]), numeric(1))
yB <- 1 + 0.8 * dB + 0.6 * vapply(nbB, function(j) mean(dB[j]), numeric(1)) + 0.4 * xB + eB
write_net("B", xB, yB, nbB)

read_net <- function(tag) {
  d <- read.csv(file.path(HERE, paste0("rd_interference_", tag, ".csv")))
  nb <- lapply(fromJSON(file.path(HERE, paste0("rd_interference_", tag, "_neighbors.json")),
                        simplifyVector = FALSE), function(v) as.integer(unlist(v)) + 1L)
  list(x = d$x, y = d$y, nb = nb, W = make_W(nb, nrow(d)))
}
A <- read_net("A"); B <- read_net("B")
# a two-step dependency graph for the dependency= case
A2 <- (A$W %*% A$W > 0) * 1

# ----------------------------------------- quadratic-form robust variance ----
tri <- function(u) pmax(0, 1 - abs(u))
qf_se <- function(fit_el, W, p, q) {
  X <- fit_el$dstar; Y <- fit_el$Yi; h <- unname(fit_el$h); b <- unname(fit_el$b)
  idx <- which(fit_el$tr)
  ok <- !is.na(X) & !is.na(Y)
  X <- X[ok]; Y <- Y[ok]; Wk <- W[idx[ok], idx[ok], drop = FALSE]
  w <- numeric(length(X)); e <- numeric(length(X))
  for (s in c(1, -1)) {
    side <- if (s > 0) X >= 0 else X < 0
    kh <- side * tri(X / h); kb <- side * tri(X / b)
    P <- outer(X / h, 0:p, `^`); Q <- outer(X / b, 0:q, `^`)
    Gh <- solve(crossprod(P, P * kh)); Gb <- solve(crossprod(Q, Q * kb))
    B <- (Gh %*% crossprod(P, kh * (X / h)^(p + 1)))[1]
    a <- as.vector((P * kh) %*% Gh[, 1])
    cq <- as.vector((Q * kb) %*% Gb[, p + 2]) / b^(p + 1)
    w <- w + s * side * (a - h^(p + 1) * B * cq)
    beta_q <- Gb %*% crossprod(Q, kb * Y)
    e[side] <- (Y - Q %*% beta_q)[side]
  }
  sqrt(as.numeric(t(w * e) %*% Wk %*% (w * e)))
}

# ------------------------------------------------------------------ fits ----
run_case <- function(net, W, args) {
  warns <- character(0)
  fit <- withCallingHandlers(
    do.call(rddinterf, c(list(Yi = net$y, Xi = net$x, neighbors = net$nb, W = W), args)),
    warning = function(w) { warns <<- c(warns, conditionMessage(w)); invokeRestart("muffleWarning") })
  p <- fit$p; q <- fit$q
  est <- lapply(fit$estimates, function(z) {
    if (!is.list(z)) return(NULL)
    out <- list(est = z$est, se = z$se, ci_l = z$ci[1], ci_u = z$ci[2],
                mean_left = z$mean_left, mean_right = z$mean_right,
                N_l = z$N_l, N_r = z$N_r, h = unname(z$h), b = unname(z$b))
    if (fit$estimator == "robust") out$se_quadform <- qf_se(z, W, p, q)
    out
  })
  list(estimates = est, warnings = warns)
}

one <- list(direct = list(c(1, 0), c(0, 0)), spillover = list(c(0, 1), c(0, 0)),
            both = list(c(1, 1), c(0, 0)), spill_treated = list(c(1, 1), c(1, 0)))
cases <- list(
  one_conv = list(net = "A", args = list(contrasts = one, exposure = "one.treated")),
  one_robust = list(net = "A", args = list(contrasts = one, exposure = "one.treated",
                                           estimator = "robust")),
  one_p2_robust = list(net = "A", args = list(contrasts = one[1:2], exposure = "one.treated",
                                              estimator = "robust", p = 2)),
  one_manual = list(net = "A", args = list(contrasts = one, exposure = "one.treated",
                                           estimator = "robust", h = 0.5, b = 0.8)),
  one_named_bw = list(net = "A", args = list(contrasts = one[1:2], exposure = "one.treated",
                                             h = list(ov_direct = 0.4, spillover = 0.6))),
  one_cutoff_subset = list(net = "A", args = list(contrasts = one[1:2], exposure = "one.treated",
                                                  cutoff = 0.1, estimator = "robust",
                                                  subset = (seq_len(nA) %% 5L) != 0L)),
  one_dep2 = list(net = "A", W = "A2", args = list(contrasts = one[1:2], exposure = "one.treated",
                                                   estimator = "robust")),
  sum_conv = list(net = "A", args = list(exposure = "sum.treated",
    contrasts = list(s10 = list(c(0, 1), c(0, 0)), s21 = list(c(0, 2), c(0, 1)),
                     d11 = list(c(1, 1), c(0, 1))))),
  sum_robust = list(net = "A", args = list(exposure = "sum.treated", estimator = "robust",
    contrasts = list(s10 = list(c(0, 1), c(0, 0)), d11 = list(c(1, 1), c(0, 1))))),
  majority_conv = list(net = "A", args = list(exposure = "majority",
    contrasts = list(m = list(c(0, 1), c(0, 0)), dm = list(c(1, 1), c(0, 0))))),
  majority_robust = list(net = "A", args = list(exposure = "majority", estimator = "robust",
    contrasts = list(m = list(c(0, 1), c(0, 0))))),
  frac_conv = list(net = "B", args = list(exposure = "frac.treated",
    contrasts = list(f21 = list(c(0, 0.5), c(0, 0.25)), d2 = list(c(1, 0.5), c(0, 0.5)),
                     f20 = list(c(0, 0.5), c(0, 0))))),
  frac_robust = list(net = "B", args = list(exposure = "frac.treated", estimator = "robust",
    contrasts = list(f21 = list(c(0, 0.5), c(0, 0.25)), d2 = list(c(1, 0.5), c(0, 0.5)))))
)
out <- list(meta = list(R = R.version.string,
                        rddinterf = as.character(packageVersion("rddinterf")),
                        seed = 20261222L),
            cases = list())
for (nm in names(cases)) {
  cs <- cases[[nm]]
  net <- if (cs$net == "A") A else B
  W <- if (!is.null(cs$W)) get(cs$W) else net$W
  res <- run_case(net, W, cs$args)
  out$cases[[nm]] <- c(list(net = cs$net, dependency = if (is.null(cs$W)) "default" else cs$W,
                            args = cs$args), res)
}
writeLines(toJSON(out, auto_unbox = TRUE, digits = I(17), null = "null", pretty = TRUE),
           file.path(HERE, "rd_interference_rddinterf_R.json"))
cat("wrote", length(out$cases), "cases\n")
