# split_alpha, propensity and the folds of sp.causal_tree against causalTree
# 0.0 (github.com/susanathey/causalTree, master of 2026-12-14).
#   Rscript tests/reference_parity/_fixtures/_generate_opt27_causal_tree_R.R
# Reads causal_tree_R_data.csv; writes opt27_causal_tree.csv (the same rows with
# a propensity, folds and an outcome) and opt27_causal_tree_R.json.
.libPaths(c("~/.cache/statspai-refs/Rlib", .libPaths()))
suppressMessages({library(causalTree); library(jsonlite); library(sandwich)})
here <- "tests/reference_parity/_fixtures/"
d <- read.csv(paste0(here, "causal_tree_R_data.csv")); n <- nrow(d)
set.seed(4)
d$p <- round(plogis(.6 * d$x2), 4); d$w <- rbinom(n, 1, d$p)
d$y <- round(.5 * d$x2 + 2 * d$w * (d$x1 > 0) + d$w * (d$x3 > .6) * (d$x1 > 0) + rnorm(n), 4)
d$fold <- sample(rep(1:4, length.out = n))
write.csv(d, paste0(here, "opt27_causal_tree.csv"), row.names = FALSE)
d <- read.csv(paste0(here, "opt27_causal_tree.csv"))
d$ipw <- ifelse(d$w == 1, 1 / d$p, 1 / (1 - d$p))
tr <- d[d$est == 0, ]; es <- d[d$est == 1, ]; out <- list()
grow <- function(data, alpha, honest_size, ...) {
  suppressWarnings(causalTree(y ~ x1 + x2 + x3, data = data, treatment = data$w,
    split.Rule = "CT", split.Honest = TRUE, cv.option = "CT", cv.Honest = TRUE,
    split.Bucket = FALSE, xval = 0, cp = 0, minsize = 20,
    HonestSampleSize = honest_size, split.alpha = alpha, cv.alpha = alpha))
}
# effect and variances of the two weighted means from lm(), one arm at a time
two <- function(data, weights = rep(1, nrow(data)), unbiased = TRUE) {
  v <- sapply(0:1, function(a) {
    m <- lm(y ~ 1, data[data$w == a, ], weights = weights[data$w == a])
    vcovHC(m, type = if (unbiased) "HC1" else "HC0")[1, 1]
  })
  c(coef(lm(y ~ w, data, weights = weights))[[2]], sum(v))
}
for (a in c(.2, .5, .8, 1)) {
  f <- grow(tr, a, 200); fr <- f$frame; leaf <- which(fr$var == "<leaf>")
  at <- match(as.character(predict(f, es)), as.character(fr$yval[leaf]))
  eff <- t(sapply(seq_along(leaf), function(k) two(es[at == k, ])))
  out[[paste0("alpha_", a)]] <- list(n = fr$n[leaf], train = fr$yval[leaf],
    gain = fr$complexity[-leaf] * fr$dev[1], variable = as.character(fr$var[-leaf]),
    cut = unname(f$splits[1, "index"]), effect = eff[, 1], se = sqrt(eff[, 2]))
}
# The criterion of the paper on held-out folds: the trees are causalTree's, cut
# back with its prune(), and the held-out rows are scored with lm()
f <- grow(tr, .5, 200); cost <- f$frame$complexity[f$frame$var != "<leaf>"] * f$frame$dev[1]
steps <- c(sort(unique(cost), decreasing = TRUE), 0)
at <- c(Inf, sqrt(steps[-1] * head(steps, -1)))
score <- sapply(at, function(penalty) sapply(1:4, function(k) {
  g <- grow(tr[tr$fold != k, ], .5, 150); test <- tr[tr$fold == k, ]
  share <- mean(tr$fold != k)
  g <- prune(g, cp = if (is.finite(penalty)) penalty * share / g$frame$dev[1] else 1)
  sum(sapply(split(test, as.character(predict(g, test))), function(z) {
    e <- two(z)
    nrow(z) * (e[1]^2 - (1 + nrow(test) / 200) * e[2])
  })) / nrow(test)
}))
size <- as.vector(table(tr$fold))
crit <- as.vector(size %*% score) / nrow(tr); se <- apply(score, 2, sd) / 2
best <- which.max(crit)
out$folds <- list(cost = steps, criterion = crit, se = se, min = best,
  one_se = min(which(crit >= crit[best] - se[best])))
# Inverse-propensity weights: the documented criterion, searched with lm()
value <- function(z) {
  e <- two(z, z$ipw, unbiased = FALSE); nrow(z) * (e[1]^2 - 3 * e[2])
}
best_cut <- function(z) {
  found <- do.call(rbind, lapply(c("x1", "x2", "x3"), function(v) {
    u <- sort(unique(z[[v]])); mid <- (u[-1] + head(u, -1)) / 2
    do.call(rbind, lapply(mid, function(m) {
      l <- z[z[[v]] < m, ]; r <- z[z[[v]] >= m, ]
      if (min(table(factor(l$w, 0:1)), table(factor(r$w, 0:1))) < 20) return(NULL)
      data.frame(variable = v, cut = m, value = value(l) + value(r))
    }))
  }))
  found[which.max(found$value), ]
}
first <- best_cut(tr); side <- function(z) z[[first$variable]] >= first$cut
second <- best_cut(tr[side(tr), ])
parts <- lapply(list(tr, es), function(z) {
  hi <- z[side(z), ]
  list(z[!side(z), ], hi[hi[[second$variable]] < second$cut, ],
    hi[hi[[second$variable]] >= second$cut, ])
})
eff <- t(sapply(parts[[2]], function(z) two(z, z$ipw)))
out$propensity <- list(first = first, second = second, root = value(tr),
  upper = value(tr[side(tr), ]), effect = eff[, 1], se = sqrt(eff[, 2]),
  train = sapply(parts[[1]], function(z) two(z, z$ipw)[1]))
# Noisy outcomes and small leaves: the best split of a node often lowers the
# criterion there, and causalTree then makes none, whatever lies below it
set.seed(8); u <- d
noise <- sapply(1:6, function(k) round(rnorm(n) + .5 * d$w * sign(d$x1 * (d$x3 - .3)), 4))
write.csv(noise, paste0(here, "opt27_causal_tree_noise.csv"), row.names = FALSE)
noise <- read.csv(paste0(here, "opt27_causal_tree_noise.csv"))
for (k in 1:6) {
  u$y <- noise[[k]]; a <- c(.2, .4, .5, .5, .8, 1)[k]
  f <- suppressWarnings(causalTree(y ~ x1 + x2 + x3, data = u[u$est == 0, ],
    treatment = u$w[u$est == 0], split.Rule = "CT", split.Honest = TRUE,
    cv.option = "CT", cv.Honest = TRUE, split.Bucket = FALSE, xval = 0, cp = 0,
    minsize = 5, minsplit = 2, HonestSampleSize = sum(u$est == 0), split.alpha = a, cv.alpha = a))
  g <- suppressWarnings(causalTree(y ~ x1 + x2 + x3, data = u, treatment = u$w,
    split.Rule = "CT", split.Honest = FALSE, cv.option = "CT", cv.Honest = FALSE,
    split.Bucket = FALSE, xval = 0, cp = 0, minsize = 5, minsplit = 2))
  leaves <- function(t) t$frame[t$frame$var == "<leaf>", ]
  out$noise[[k]] <- list(alpha = a, honest = leaves(f)$yval, honest_n = leaves(f)$n,
    adaptive = leaves(g)$yval, adaptive_n = leaves(g)$n)
}
out$versions <- list(R = R.version.string, causalTree = "0.0 (master, 2026-12-14)")
write_json(out, paste0(here, "opt27_causal_tree_R.json"), digits = I(15), auto_unbox = TRUE)
