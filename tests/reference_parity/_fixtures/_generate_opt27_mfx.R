# marginaleffects after WEIGHTED fits: wts = TRUE / FALSE in the six functions,
# with every named change of variables =, counterfactual predictions and groups
# (2026-12-27). Data: opt27_np.csv (ties, missing regressors and weights).
#   Rscript _generate_opt27_mfx.R
# Jacobians by Richardson extrapolation; a slope is a central difference over
# eps in marginaleffects, so it is run at two steps and extrapolated to zero.
# Its Jacobian is a difference of differences, whose rounding error of 5e-7 at
# numDeriv's default step falls to 1e-9 with d = 0.01 (exact values: the OLS).
suppressMessages({library(marginaleffects); library(sandwich); library(jsonlite)})
f <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
here <- dirname(normalizePath(f))
d <- read.csv(file.path(here, "opt27_np.csv"))
d$up <- as.integer(d$y > 1); d$cnt <- pmax(0, floor(2 * d$m)); d$dd <- as.integer(d$o > 0); d$u <- factor(d$u)
d <- d[complete.cases(d[, c("y", "a", "w", "u", "z", "wt", "g")]), ]
tight <- glm.control(epsilon = 1e-15, maxit = 100)
ols <- lm(y ~ a * w + I(w^2) + u + dd, d, weights = wt)
fits <- list(lm = list(ols, vcovHC(ols, "HC1")), lmcl = list(ols, vcovCL(ols, ~g, type = "HC1")))
# robust variances of the likelihood fits, n / (n - 1) and without a df factor
rob <- function(m) { V <- vcov(m); s <- model.matrix(m) * residuals(m, "response") * d$wt; n <- nrow(s); V %*% crossprod(s) %*% V * n / (n - 1) }
one <- suppressWarnings(glm(up ~ a * w + u + dd, binomial, d, weights = wt, control = tight))
two <- suppressWarnings(glm(cnt ~ a + z * w + u, poisson, d, weights = wt, control = tight))
fits$logit <- list(one, vcov(one)); fits$logit_robust <- list(one, rob(one)); fits$poisson <- list(two, vcov(two))
table <- function(x) { x <- as.data.frame(x); x <- head(x, 8)
  x[, intersect(names(x), c("term", "contrast", "dd", "u", "estimate", "std.error", "conf.low", "conf.high")), drop = FALSE] }
rich <- list("richardson", r = 4)
out <- list(marginaleffects = as.character(packageVersion("marginaleffects")))
for (nm in names(fits)) { m <- fits[[nm]][[1]]; V <- fits[[nm]][[2]]
  for (w in c(TRUE, FALSE)) { key <- paste(nm, if (w) "weighted" else "unweighted", sep = "_"); r <- list()
    go <- function(fun, ..., nd = rich) table(suppressWarnings(do.call(fun, list(m, vcov = V, wts = w, numderiv = nd, ...))))
    r$avg_predictions <- go(avg_predictions); r$predictions_by <- go(predictions, by = "u"); r$predictions <- go(predictions, newdata = d[1:8, ], type = "response")
    if (nm != "poisson") r$counterfactual <- go(avg_predictions, variables = list(dd = 0:1))
    r$counterfactual_u <- go(avg_predictions, variables = "u")
    for (ch in c("sd", "2sd", "iqr", "minmax")) { r[[paste0("avg_", ch)]] <- go(avg_comparisons, variables = list(w = ch))
      r[[paste0("unit_", ch)]] <- go(comparisons, variables = list(w = ch), newdata = d[1:8, ]); r[[paste0("by_", ch)]] <- go(comparisons, variables = list(w = ch), by = "u") }
    for (ch in c("reference", "sequential", "pairwise")) { r[[paste0("avg_", ch)]] <- go(avg_comparisons, variables = list(u = ch))
      r[[paste0("unit_", ch)]] <- go(comparisons, variables = list(u = ch), newdata = d[1:8, ]) }
    slope <- function(fun, ...) { A <- lapply(c(.004, .002), function(e) go(fun, eps = e, nd = c(rich, d = .01), ...)); x <- A[[2]]
      for (k in c("estimate", "std.error")) x[[k]] <- (4 * A[[2]][[k]] - A[[1]][[k]]) / 3
      x[, setdiff(names(x), c("conf.low", "conf.high"))] }
    r$avg_slopes <- slope(avg_slopes, variables = "w"); r$slopes <- slope(slopes, variables = "w", newdata = d[1:8, ]); r$slopes_by <- slope(slopes, variables = "w", by = "u")
    out[[key]] <- r; message(key, " ", round(proc.time()[[3]])) } }
write_json(out, file.path(here, "opt27_mfx_R.json"), auto_unbox = TRUE, digits = NA)
