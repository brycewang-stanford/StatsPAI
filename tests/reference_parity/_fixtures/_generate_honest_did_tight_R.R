#!/usr/bin/env Rscript
# HonestDiD 0.2.8 smoothness FLCI (Delta^SD) with its three numerical
# approximations removed one after the other, on its own BCdata_EventStudy
# (the inputs of honest_did_moments_R.json) and on the BCdata / mpdta cases of
# honest_did_options_R.json. The convex program is HonestDiD's in every run.
#
#   stock    as shipped: folded-normal quantile from 1e6 draws.
#   exactq   findOptimalFLCI with .qfoldednormal replaced by the root of the
#            folded-normal CDF; nothing else changes.
#   tight    exactq, plus the cone program solved by CLARABEL at 1e-13 instead
#            of ECOS at 1e-8, plus the optimal h from the root of the
#            derivative of the half-length (fourth-order central difference)
#            instead of a bisection with step |h0| eps^(1/3).
#
# The breakdown block goes to honest_breakdown_tight_R.json.
#
#   Rscript tests/reference_parity/_fixtures/_generate_honest_did_tight_R.R [cases|breakdown]
suppressPackageStartupMessages({ library(HonestDiD); library(jsonlite) })
here <- "tests/reference_parity/_fixtures"
exact_q <- function(p, mu = 0, sd = 1, numSims = 10^6, seed = 0) {
  vapply(mu, function(m) {
    m <- abs(m)
    stats::uniroot(function(q) stats::pnorm((q - m) / sd) - stats::pnorm((-q - m) / sd) - p,
                   c(0, m + 20 * sd), tol = 1e-15)$root
  }, numeric(1))
}
tight_psolve <- function(problem, solver = NULL, ...) {
  value <- NULL
  for (tol in c(1e-13, 1e-12, 1e-11, 1e-10, 1e-9)) {
    value <- tryCatch(CVXR::psolve(problem, solver = "CLARABEL", tol_gap_abs = tol,
                                   tol_gap_rel = tol, tol_feas = tol, max_iter = 500L),
                      error = function(e) NULL)
    if (!is.null(value) && CVXR::status(problem) == "optimal") break
  }
  if (is.null(value)) stop("CLARABEL returned no solution at any tolerance")
  list(value = value, status = CVXR::status(problem),
       getValue = function(variable) CVXR::value(variable))
}
shipped <- function(b, S, npre, npost, l, M, alpha) {
  r <- suppressWarnings(findOptimalFLCI(b, S, M = M, numPrePeriods = npre,
         numPostPeriods = npost, l_vec = matrix(l, ncol = 1), alpha = alpha))
  list(lb = r$FLCI[1], ub = r$FLCI[2], weights = as.numeric(unlist(r$optimalVec)))
}
tight <- function(b, S, npre, npost, l, M, alpha) {
  # The interval is equivariant to the unit of the coefficients; the cone
  # solver's absolute tolerances are not, so solve in standard-error units.
  u <- sqrt(max(diag(S))); b <- b / u; S <- S / u^2; M <- M / u
  l <- matrix(l, ncol = 1)
  h0 <- HonestDiD:::.findHForMinimumBias(S, npre, npost, l)
  hmin <- HonestDiD:::.findLowestH(S, npre, npost, l)
  bias <- function(h) HonestDiD:::.findWorstCaseBiasGivenH(h, S, npre, npost, l)
  f <- function(h) exact_q(1 - alpha, M * bias(h)$value / h) * h
  h <- stats::optimize(f, c(hmin * (1 + 1e-6), h0), tol = 1e-7)$minimum
  d <- function(h) {
    e <- 1e-3 * h
    (f(h - 2 * e) - 8 * f(h - e) + 8 * f(h + e) - f(h + 2 * e)) / (12 * e)
  }
  lo <- h * (1 - 2e-3); hi <- h * (1 + 2e-3)
  interior <- lo * (1 - 2e-3) > hmin && hi * (1 + 2e-3) < h0 && d(lo) * d(hi) < 0
  if (interior) h <- stats::uniroot(d, c(lo, hi), tol = 1e-13)$root
  bd <- bias(h)
  w <- c(unlist(bd$optimal.l), l)
  half <- exact_q(1 - alpha, M * bd$value / h) * h
  list(lb = u * (sum(w * b) - half), ub = u * (sum(w * b) + half), half = u * half, h = u * h,
       weights = as.numeric(w), status = bd$status, interior = interior)
}
bc <- fromJSON(file.path(here, "honest_did_moments_R.json"))
opt <- fromJSON(file.path(here, "honest_did_options_R.json"), simplifyVector = TRUE)
cases <- list()
npost <- bc$num_post
for (tg in c("e0", "avg")) for (M in bc$M[bc$M > 0]) cases[[length(cases) + 1]] <- list(
  id = paste0("moments_", tg), b = bc$betahat, S = bc$sigma, npre = bc$num_pre, M = M, alpha = 0.05,
  l = if (tg == "e0") c(1, rep(0, npost - 1)) else rep(1 / npost, npost))
for (id in names(opt$cases)) {
  cs <- opt$cases[[id]]
  if (cs$method != "smoothness") next
  inp <- opt$inputs[[cs$input]]
  for (M in cs$M[cs$M > 0]) cases[[length(cases) + 1]] <- list(
    id = id, b = inp$betahat, S = inp$sigma, npre = sum(inp$times < 0), M = M,
    alpha = cs$alpha, l = cs$l_vec)
}
stock_q <- getFromNamespace(".qfoldednormal", "HonestDiD")
stock_ps <- getFromNamespace(".psolve", "HonestDiD")
what <- commandArgs(trailingOnly = TRUE)
if (!length(what)) what <- c("cases", "breakdown")
meta <- list(R = R.version.string,
             HonestDiD = as.character(packageVersion("HonestDiD")),
             CVXR = as.character(packageVersion("CVXR")))
if ("cases" %in% what) {
  out <- lapply(cases, function(cs) {
    a <- list(cs$b, cs$S, cs$npre, length(cs$l), cs$l, cs$M, cs$alpha)
    assignInNamespace(".qfoldednormal", stock_q, ns = "HonestDiD")
    assignInNamespace(".psolve", stock_ps, ns = "HonestDiD")
    s <- do.call(shipped, a)
    assignInNamespace(".qfoldednormal", exact_q, ns = "HonestDiD")
    e <- do.call(shipped, a)
    assignInNamespace(".psolve", tight_psolve, ns = "HonestDiD")
    t <- do.call(tight, a)
    cat(cs$id, cs$M, t$status, t$interior, "\n")
    c(cs, list(stock = s, exactq = e, tight = t))
  })
  write_json(list(meta = meta, cases = out),
             file.path(here, "honest_did_tight_R.json"), digits = NA, auto_unbox = TRUE)
}
if ("breakdown" %in% what) {
  # HonestDiD has no breakdown function. At the M that sp.breakdown_m returns
  # (typed in here), its converged interval must end at zero.
  at <- c(moments_e0 = 0.21939793799729643, moments_avg = 0.062714943211715,
          bc_flci_e2 = 0.059356826582949544, mp_flci_avg = 0.002864963756569161,
          mp_flci_e3 = 0.001106788648145007)
  ids <- vapply(cases, function(cs) cs$id, "")
  assignInNamespace(".qfoldednormal", exact_q, ns = "HonestDiD")
  assignInNamespace(".psolve", tight_psolve, ns = "HonestDiD")
  breakdown <- lapply(names(at), function(id) {
    cs <- cases[[match(id, ids)]]
    t <- tight(cs$b, cs$S, cs$npre, length(cs$l), cs$l, at[[id]], cs$alpha)
    cat("breakdown", id, t$lb, t$ub, "\n")
    list(id = id, M = at[[id]], lb = t$lb, ub = t$ub, half = t$half)
  })
  write_json(list(meta = meta, breakdown = breakdown),
             file.path(here, "honest_breakdown_tight_R.json"), digits = NA, auto_unbox = TRUE)
}
