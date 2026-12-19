# Reference values for tests/reference_parity/test_conformal_strata_parity.py
#
# cfcausal (Lei and Candes; MIT licence, GitHub lihualei71/cfcausal) is the
# authors' implementation of split conformal inference for counterfactuals.
# sp.conformal_fair_ite and sp.conformal_ite_multidp are built from its
# unweighted mean-score band: one band per arm at alpha / 2 (per protected
# group, or per decision point at alpha / (2 K)), combined into an interval
# for the effect by cfcausal's naive rule [L1 - U0, U1 - L0]. Every split is
# supplied (conformal_strata_spec.json), the outcome learner is lm, and
# useInf = FALSE returns the largest score when the conformal rank exceeds
# the calibration size, as both StatsPAI functions do.
#
# The stratification itself (which rows calibrate which band, the largest
# half-width for a group too small to calibrate, the sum over stages) is
# done here in a few lines of R; cfcausal has no function for it.
#
# Run from the repository root (cfcausal 0.2.1, commit e4ca670, installed):
#   Rscript tests/reference_parity/_fixtures/_generate_conformal_strata_R.R

fx <- "tests/reference_parity/_fixtures"
suppressPackageStartupMessages({
  library(cfcausal)
  library(jsonlite)
})
spec <- fromJSON(file.path(fx, "conformal_strata_spec.json"), simplifyVector = FALSE)
idx <- function(v) as.integer(unlist(v))
num <- function(v) format(as.numeric(v), digits = 17)

lmfun <- function(Y, X, Xtest) {
  X <- as.data.frame(X); Xtest <- as.data.frame(Xtest)
  colnames(Xtest) <- colnames(X)
  fit <- lm(Y ~ ., data = cbind(Y = Y, X))
  unname(predict(fit, newdata = Xtest))
}
band <- function(X, Y, train, calib, Xtest, alpha) {
  obj <- conformal(rbind(X[train, , drop = FALSE], X[calib, , drop = FALSE]),
                   c(Y[train], Y[calib]), type = "mean", side = "two",
                   outfun = lmfun, wtfun = NULL, trainid = seq_along(train))
  out <- predict(obj, Xtest, alpha = alpha, wthigh = Inf, wtlow = 0, useInf = FALSE)
  list(lower = out$lower, upper = out$upper, point = obj$Ymodel(Xtest))
}

out <- list(fair = list(), multidp = list())

# ---- conformal_fair_ite --------------------------------------------------
fair <- read.csv(file.path(fx, "conformal_strata_fair.csv"))
Xf <- as.matrix(fair[, c("x1", "x2")])
for (key in names(spec$fair)) {
  s <- spec$fair[[key]]
  half <- c(); point <- NULL
  for (g in names(s$calib)) {
    c1 <- idx(s$calib[[g]][["1"]]); c0 <- idx(s$calib[[g]][["0"]])
    if (length(c1) < 5 || length(c0) < 5) { half[g] <- NA; next }
    b1 <- band(Xf, fair$y, idx(s$train[["1"]]), c1, Xf, s$alpha / 2)
    b0 <- band(Xf, fair$y, idx(s$train[["0"]]), c0, Xf, s$alpha / 2)
    point <- b1$point - b0$point
    # the band is point +/- q for every test row: read q off the first row
    hw <- ((b1$upper - b0$lower) - (b1$lower - b0$upper)) / 2
    stopifnot(max(abs(hw - hw[1])) < 1e-12)
    half[g] <- hw[1]
  }
  small <- names(half)[is.na(half)]
  half[is.na(half)] <- max(half, na.rm = TRUE)
  q <- half[as.character(fair$grp)]
  out$fair[[key]] <- list(
    alpha = s$alpha, small_groups = as.list(small),
    point = num(point), lower = num(point - q), upper = num(point + q),
    group_widths = as.list(setNames(num(2 * half), names(half)))
  )
}

# ---- conformal_ite_multidp -----------------------------------------------
md <- read.csv(file.path(fx, "conformal_strata_multidp.csv"))
hist <- list(c("x1", "x2"), c("x1", "x2", "y1", "d1"))
ycol <- c("y1", "y2")
for (key in names(spec$multidp)) {
  s <- spec$multidp[[key]]
  K <- length(s$stages); lo <- 0; up <- 0; stages <- list()
  for (k in seq_len(K)) {
    X <- as.matrix(md[, hist[[k]]]); Y <- md[[ycol[k]]]
    st <- s$stages[[k]]
    a <- s$alpha / K / 2
    b1 <- band(X, Y, idx(st[["1"]]$train), idx(st[["1"]]$calib), X, a)
    b0 <- band(X, Y, idx(st[["0"]]$train), idx(st[["0"]]$calib), X, a)
    l <- b1$lower - b0$upper; u <- b1$upper - b0$lower
    stages[[k]] <- list(lower = num(l), upper = num(u))
    lo <- lo + l; up <- up + u
  }
  out$multidp[[key]] <- list(alpha = s$alpha, stages = stages,
                             cumulative = list(lower = num(lo), upper = num(up)))
}

out$versions <- list(
  R = R.version.string,
  cfcausal = as.character(packageVersion("cfcausal")),
  cfcausal_commit = "e4ca6706599873505e1cce2d8cf0078ceff5d2e6"
)
writeLines(toJSON(out, auto_unbox = TRUE, pretty = TRUE, digits = NA),
           file.path(fx, "conformal_strata_R.json"))
cat("wrote conformal_strata_R.json\n")
