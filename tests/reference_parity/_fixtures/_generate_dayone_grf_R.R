#!/usr/bin/env Rscript
# R side of "grf_stata grows the forest of grf" (dayone_grf_R.csv) and the
# nuisance columns both sides use (dayone_grf_data.csv).
#
# Data: the first 200 rows of each design of grf_family_stat_data.csv. Every
# forest has 500 trees, seed 101000, one thread and the nuisance estimates of
# the data file, so nothing but the engine can differ from the Stata side
# (_generate_dayone_grf.do). From the repository root:
#
#   Rscript tests/reference_parity/_fixtures/_generate_dayone_grf_R.R
suppressMessages(library(grf))
here <- "tests/reference_parity/_fixtures"
raw <- read.csv(file.path(here, "grf_family_stat_data.csv"))
N <- 200; B <- 500; S <- 101000
take <- function(design) raw[raw$design == design, ][1:N, ]
xs <- function(d) as.matrix(d[, paste0("x", 1:5)])
nuis <- function(d, v) predict(regression_forest(xs(d), v, num.trees = B, seed = 7,
                                                 num.threads = 1))$predictions
rows <- list(); out <- list()
keep <- function(stat, value) out[[length(out) + 1]] <<-
  data.frame(stat = stat, i = seq_along(value), value = value)
pred <- function(f) predict(f, num.threads = 1)$predictions
hold <- function(design, d, extra) {
  e <- data.frame(design = design, i = 1:N, d[, paste0("x", 1:5)])
  for (v in c("Y", "W", "W2", "Z", "D", "yh", "wh", "wh2", "zh", "num", "den"))
    e[[v]] <- if (v %in% names(extra)) extra[[v]] else NA
  rows[[design]] <<- e
}

d <- take("iv")
yh <- nuis(d, d$Y); wh <- nuis(d, d$W); zh <- nuis(d, d$Z)
hold("iv", d, list(Y = d$Y, W = d$W, Z = d$Z, yh = yh, wh = wh, zh = zh))
f <- causal_forest(xs(d), d$Y, d$W, Y.hat = yh, W.hat = wh, num.trees = B, seed = S, num.threads = 1)
keep("causal", pred(f))
a <- average_treatment_effect(f); keep("ate", unname(a))
b <- best_linear_projection(f, xs(d)[, 1:2]); keep("blp_b", b[, 1]); keep("blp_se", b[, 2])
g <- test_calibration(f); keep("calib_b", g[, 1]); keep("calib_se", g[, 2])
keep("scores", get_scores(f))
f <- instrumental_forest(xs(d), d$Y, d$W, d$Z, Y.hat = yh, W.hat = wh, Z.hat = zh,
                         num.trees = B, seed = S, num.threads = 1)
keep("instrumental", pred(f))

d <- take("quantile")
hold("quantile", d, list(Y = d$Y, W = d$Y^2))
f <- regression_forest(xs(d), d$Y, num.trees = B, seed = S, num.threads = 1)
keep("regression", pred(f))
# the Stata command grows its own forest, without groups of trees
f <- regression_forest(xs(d), d$Y, ci.group.size = 1, num.trees = B, seed = S, num.threads = 1)
keep("importance", as.vector(variable_importance(f)))
sf <- split_frequencies(f, 4); for (j in 1:4) keep(paste0("split_frequencies", j), sf[j, ])
f <- multi_regression_forest(xs(d), cbind(d$Y, d$Y^2), num.trees = B, seed = S, num.threads = 1)
p <- pred(f); keep("multi_regression1", p[, 1]); keep("multi_regression2", p[, 2])
f <- quantile_forest(xs(d), d$Y, quantiles = c(.1, .5, .9), num.trees = B, seed = S, num.threads = 1)
p <- pred(f); for (j in 1:3) keep(paste0("quantile", j), p[, j])

d <- take("multiarm")
w1 <- as.numeric(d$W == 1); w2 <- as.numeric(d$W == 2)
yh <- nuis(d, d$Y); h1 <- nuis(d, w1); h2 <- nuis(d, w2)
hold("multiarm", d, list(Y = d$Y, W = w1, W2 = w2, Z = d$W, yh = yh, wh = h1, wh2 = h2))
f <- multi_arm_causal_forest(xs(d), d$Y, factor(d$W), Y.hat = yh,
                             W.hat = cbind(`0` = 1 - h1 - h2, `1` = h1, `2` = h2),
                             num.trees = B, seed = S, num.threads = 1)
p <- pred(f)[, , 1]; keep("multi_arm1", p[, 1]); keep("multi_arm2", p[, 2])
f <- probability_forest(xs(d), factor(d$W), ci.group.size = 1, num.trees = B, seed = S, num.threads = 1)
p <- pred(f); for (j in 1:3) keep(paste0("probability", j), p[, j])

d <- take("lm")
yh <- nuis(d, d$Y); h1 <- nuis(d, d$W); h2 <- nuis(d, d$W2)
hold("lm", d, list(Y = d$Y, W = d$W, W2 = d$W2, yh = yh, wh = h1, wh2 = h2))
f <- lm_forest(xs(d), d$Y, cbind(d$W, d$W2), Y.hat = yh, W.hat = cbind(h1, h2),
               num.trees = B, seed = S, num.threads = 1)
p <- pred(f)[, , 1]; keep("lm1", p[, 1]); keep("lm2", p[, 2])

# Survival: outcomes rounded to a grid, so that both sides hold the same
# failure times. The causal forest needs a treatment: the sign of x3 plus noise.
d <- take("survival")
t <- pmax(round(d$Y, 1), 0.1); set.seed(3); w <- rbinom(N, 1, plogis(0.5 * d$x3))
wh <- nuis(d, w)
f <- survival_forest(xs(d), t, d$D, num.trees = B, seed = S, num.threads = 1)
p <- predict(f, num.threads = 1); keep("failure_times", p$failure.times)
for (j in 1:5) keep(paste0("survival", j), p$predictions[, j])
f <- causal_survival_forest(xs(d), t, w, d$D, W.hat = wh, horizon = 1,
                            num.trees = B, seed = S, num.threads = 1)
keep("causal_survival", pred(f))
hold("survival", d, list(Y = t, D = d$D, W = w, wh = wh,
                         num = f[["_psi"]]$numerator, den = f[["_psi"]]$denominator))

# Predictions: the first 60 rows are enough to pin a forest.
res <- do.call(rbind, out)
full <- c("causal", "scores")
res <- res[res$i <= 60 | res$stat %in% full, ]
w17 <- function(x) { n <- sapply(x, is.numeric); x[n] <- lapply(x[n], function(v)
  ifelse(is.na(v), "", trimws(formatC(v, digits = 17, format = "g")))); x }
write.csv(w17(do.call(rbind, rows)), file.path(here, "dayone_grf_data.csv"), row.names = FALSE, quote = FALSE)
write.csv(w17(rbind(res, data.frame(stat = "grf_version", i = 1:3,
  value = unlist(packageVersion("grf"))))), file.path(here, "dayone_grf_R.csv"), row.names = FALSE, quote = FALSE)
