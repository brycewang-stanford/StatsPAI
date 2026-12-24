# Reference values for tests/reference_parity/test_ivmte_bounds_R_parity.py
# (sp.ivmte_bounds(criterion_tol=) against ivmte::ivmte, Shea and
# Torgovitsky's implementation of Mogstad, Santos and Torgovitsky 2018).
#
# Run from this folder, with ivmte in a private library:
#   R_LIBS=~/.statspai-rlib-pc-iv2 Rscript _generate_ivmte_bounds_R.R
# Reads ivmte_bounds_discrete.csv and ivmte_bounds_continuous.csv; writes
# ivmte_bounds_R.json at 17 significant digits. ivmte (GPL) is run as a
# black box with the free solver lpSolveAPI; its direct-regression mode
# needs Gurobi or MOSEK and is not used.
#
# What is passed so that the two sides state the same problem:
# * point = FALSE: always the two-step bounds, never the GMM point estimate;
# * the IV-like moments are the coefficients of the saturated regression
#   y ~ 0 + d:cell + (1 - d):cell, i.e. the mean outcome in every
#   (treatment arm, instrument cell). For the continuous instrument the
#   cells are bins of the fitted propensity score, cut exactly as
#   sp.ivmte_bounds cuts them (see bins() below);
# * polynomial MTRs in u of the stated degree, the same in both arms,
#   bounded between m.lb and m.ub;
# * a logit propensity score.
suppressPackageStartupMessages({
  library(ivmte)
  library(jsonlite)
})
mtr <- function(K) {
  as.formula(paste("~", paste(c("u", if (K > 1) paste0("I(u^", 2:K, ")")),
                              collapse = "+")))
}
# sp.ivmte_bounds: edges at the quantiles (type 7) of the fitted propensity
# score, the outer two widened to 0 and 1, duplicates dropped; bins closed
# on the left, the last one closed on both sides.
bins <- function(p, nb) {
  e <- quantile(p, seq(0, 1, length.out = nb + 1), type = 7, names = FALSE)
  e[1] <- min(e[1], 0)
  e[nb + 1] <- max(e[nb + 1], 1)
  cut(p, breaks = unique(e), right = FALSE, include.lowest = TRUE,
      labels = FALSE)
}

disc <- read.csv("ivmte_bounds_discrete.csv")
cont <- read.csv("ivmte_bounds_continuous.csv")
ps <- glm(d ~ z1, family = binomial, data = cont,
          control = glm.control(epsilon = 1e-14, maxit = 100))
cont$cell <- bins(fitted(ps), 5)
disc$cell_z <- disc$z
disc$cell_zb <- disc$zb
# the mirrored outcome 1 - y has an increasing MTE, so that a decreasing-MTE
# restriction binds
disc$yr <- 1 - disc$y
cont$yr <- 1 - cont$y

one <- function(id, design, K, target, lb = 0, ub = 1, dec = FALSE,
                tol = 1e-4, late = NULL, outcome = "y", nu = NULL) {
  if (design == "z4") {
    data <- disc; prop <- d ~ factor(z)
    iv <- y ~ 0 + d:factor(cell_z) + I(1 - d):factor(cell_z)
  } else if (design == "zb") {
    data <- disc; prop <- d ~ zb
    iv <- y ~ 0 + d:factor(cell_zb) + I(1 - d):factor(cell_zb)
  } else {
    data <- cont; prop <- d ~ z1
    iv <- y ~ 0 + d:factor(cell) + I(1 - d):factor(cell)
  }
  if (outcome == "yr") iv <- update(iv, yr ~ .)
  args <- list(data = data, m0 = mtr(K), m1 = mtr(K), propensity = prop,
               link = "logit", ivlike = iv, m0.lb = lb, m0.ub = ub,
               m1.lb = lb, m1.ub = ub, solver = "lpsolveapi", noisy = FALSE,
               point = FALSE, criterion.tol = tol,
               target = if (target == "late") "genlate" else target)
  if (dec) args$mte.dec <- TRUE
  if (!is.null(late)) {
    args$genlate.lb <- late[1]
    args$genlate.ub <- late[2]
  }
  # nu points of u, both for the first program and for the audit
  if (!is.null(nu)) args[c("initgrid.nu", "audit.nu")] <- nu
  r <- suppressWarnings(do.call(ivmte, args))
  list(id = id, design = design, outcome = outcome, degree = K,
       target = target, lb = lb,
       ub = ub, decreasing = dec, criterion_tol = tol,
       late = if (is.null(late)) NULL else late,
       lower = r$bounds[[1]], upper = r$bounds[[2]],
       criterion_min = r$audit.criterion)
}

cases <- list()
add <- function(...) cases[[length(cases) + 1]] <<- one(...)
i <- 0
nid <- function() { i <<- i + 1; sprintf("c%02d", i) }
for (design in c("z4", "zb", "bins")) {
  # linear MTRs: outcome bounds and a decreasing MTE are exact on any grid.
  # quadratic MTRs: outcome bounds only (see the test's docstring).
  for (K in 1:2) for (tg in c("ate", "att", "atu")) add(nid(), design, K, tg)
  add(nid(), design, 1, "late", late = c(0.3, 0.7))
  add(nid(), design, 2, "late", late = c(0.3, 0.7))
  add(nid(), design, 1, "ate", dec = TRUE)
  add(nid(), design, 1, "att", dec = TRUE)
}
add(nid(), "zb", 2, "ate", lb = -0.5, ub = 1.5)
add(nid(), "zb", 2, "att", lb = -0.5, ub = 1.5)
add(nid(), "z4", 2, "ate", tol = 0.05)
add(nid(), "bins", 2, "atu", tol = 0.05)
for (design in c("z4", "zb", "bins")) {
  add(nid(), design, 1, "ate", outcome = "yr")
  add(nid(), design, 1, "ate", dec = TRUE, outcome = "yr")
  add(nid(), design, 1, "att", dec = TRUE, outcome = "yr")
}
# cubic MTRs: the outcome bound can bind between grid points, so the two
# audit grids give slightly different answers (not part of the strict set)
add(nid(), "zb", 3, "ate")

# the same case with a grid fine enough that its spacing no longer matters
cubic_fine <- one("cubic_fine", "zb", 3, "ate", nu = 2000)

out <- list(
  versions = list(R = R.version.string,
                  ivmte = as.character(packageVersion("ivmte")),
                  lpSolveAPI = as.character(packageVersion("lpSolveAPI"))),
  cubic_fine = cubic_fine,
  cases = cases
)
write(toJSON(out, digits = 17, auto_unbox = TRUE, pretty = TRUE, null = "null"),
      "ivmte_bounds_R.json")
