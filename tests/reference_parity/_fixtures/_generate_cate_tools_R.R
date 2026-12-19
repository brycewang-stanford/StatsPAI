#!/usr/bin/env Rscript
# R references for test_cate_tools_R_parity.py, on cate_tools_data.csv.
#
#   policy_targeting  maq::maq (one arm, unit cost): average_gain(), predict()
#   cate_summary      stats::quantile(type = 7), sd, IQR
#   cate_by_group     cut() at type-7 quantiles, group mean and sd / sqrt(n)
#   cluster_cate      stats::kmeans(nstart = 10) + Welch stats::t.test
#   focal_cate        glmnet ridge logit (lambda = 1 / n, not standardised),
#                     lm() per arm, lm() of the AIPW score, sandwich HC1
#
#   R_LIBS=~/.statspai-rlib-pc-forest2 Rscript \
#       tests/reference_parity/_fixtures/_generate_cate_tools_R.R
suppressMessages({library(maq); library(glmnet); library(sandwich); library(jsonlite)})
here <- "tests/reference_parity/_fixtures"
d <- read.csv(file.path(here, "cate_tools_data.csv"))
n <- nrow(d); tau <- d$tau
out <- list(versions = list(
  R = R.version.string, maq = as.character(packageVersion("maq")),
  glmnet = as.character(packageVersion("glmnet")),
  sandwich = as.character(packageVersion("sandwich"))))

## ---- policy_targeting: maq with reward = DR.scores = tau, cost = 1 --------
mq <- maq(as.matrix(tau), as.matrix(rep(1, n)), as.matrix(tau))
target <- function(budget) {
  # maq accumulates the spend along its path in floating point, so at an
  # integer budget one further unit can carry an allocation of order 1e-12;
  # the allocation is rounded and the size of that remainder is recorded.
  spend <- budget / n
  alloc <- predict(mq, spend)[, 1]
  list(budget = budget,
       gain = unname(average_gain(mq, spend)["estimate"]) * n,
       policy = as.integer(round(alloc)),
       max_fraction = max(abs(alloc - round(alloc))))
}
out$targeting <- list(cases = lapply(c(1, 60, 180, 300, n), target),
                      n_positive = sum(tau > 0), sum_all = sum(tau), mean_all = mean(tau))

## ---- cate_summary ------------------------------------------------------------
out$summary <- list(
  mean = mean(tau), sd = sd(tau), min = min(tau),
  q25 = unname(quantile(tau, 0.25, type = 7)), median = median(tau),
  q75 = unname(quantile(tau, 0.75, type = 7)), max = max(tau),
  frac_positive = mean(tau > 0), iqr = IQR(tau, type = 7), n = n)

## ---- cate_by_group -----------------------------------------------------------
by_group <- function(lab) {
  z <- qnorm(0.975)
  lapply(sort(unique(lab)), function(g) {
    v <- tau[lab == g]; m <- mean(v); se <- sd(v) / sqrt(length(v))
    list(n = length(v), mean = m, se = se, lo = m - z * se, hi = m + z * se)
  })
}
qgroup <- function(v, k) as.integer(cut(v, quantile(v, (0:k) / k, type = 7),
                                        include.lowest = TRUE))
out$by_group <- list(cate4 = by_group(qgroup(tau, 4)), x1_5 = by_group(qgroup(d$x1, 5)),
                     g = by_group(d$g))

## ---- cluster_cate ------------------------------------------------------------
set.seed(1)
km <- kmeans(d[, c("c1", "c2")], centers = 3, nstart = 10)
ord <- order(km$centers[, "c1"])
out$cluster <- lapply(ord, function(k) {
  m <- km$cluster == k
  t <- t.test(d$yc[m & d$d == 1], d$yc[m & d$d == 0])   # Welch
  est <- unname(t$estimate[1] - t$estimate[2])
  list(n = sum(m), centre_c1 = unname(km$centers[k, "c1"]), cate = est,
       se = unname(t$stderr), lo = est - qnorm(0.975) * t$stderr,
       hi = est + qnorm(0.975) * t$stderr)
})

## ---- focal_cate --------------------------------------------------------------
X <- as.matrix(d[, c("x1", "x2")])
g <- glmnet(X, d$d, family = "binomial", alpha = 0, lambda = 1 / n,
            standardize = FALSE, thresh = 1e-16, maxit = 1e7)
ps <- as.vector(predict(g, X, type = "response"))
ps <- pmin(pmax(ps, 0.02), 0.98)
newx <- data.frame(x1 = c(0, 1, -1, 0.5), x2 = c(0, 0.5, 1, -2))
focal <- function(yname) {
  dd <- data.frame(Y = d[[yname]], x1 = d$x1, x2 = d$x2)
  m1 <- lm(Y ~ x1 + x2, dd[d$d == 1, ]); m0 <- lm(Y ~ x1 + x2, dd[d$d == 0, ])
  mu1 <- predict(m1, dd); mu0 <- predict(m0, dd)
  dd$psi <- mu1 - mu0 + d$d * (dd$Y - mu1) / ps - (1 - d$d) * (dd$Y - mu0) / (1 - ps)
  fit <- lm(psi ~ x1 + x2, dd)
  V <- vcovHC(fit, type = "HC1"); Z <- cbind(1, as.matrix(newx))
  list(coef = unname(coef(fit)), cate = unname(predict(fit, newx)),
       se = sqrt(rowSums((Z %*% V) * Z)))
}
out$focal <- list(newx = newx, ps_head = ps[1:5], clipped = sum(ps == 0.02 | ps == 0.98),
                  y = focal("y"), y2 = focal("y2"))

write_json(out, file.path(here, "cate_tools_R.json"), digits = 17, auto_unbox = TRUE)
cat("wrote cate_tools_R.json\n")
