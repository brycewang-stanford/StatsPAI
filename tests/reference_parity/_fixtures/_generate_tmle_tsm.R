# R side of test_tmle_tsm_parity.py: tmle::tmle, one call per treatment level
# with A = 1{a == level} and the nuisances supplied, so only the targeting and
# the influence function are compared.
suppressPackageStartupMessages(library(tmle))
set.seed(20261214)
n <- 600
x1 <- round(rnorm(n), 6); x2 <- rbinom(n, 1, .4)
e <- cbind(1, exp(.5 * x1), exp(.4 * x2 - .2)); e <- e / rowSums(e)
a <- apply(e, 1, function(p) sample(0:2, 1, prob = p))
y <- round(1 + .5 * (a == 1) + 1.2 * (a == 2) + x1 + .5 * x2 + rnorm(n), 6)
yb <- rbinom(n, 1, plogis(-.5 + .5 * (a == 1) + .9 * (a == 2) + .6 * x1))
df <- data.frame(y, yb, a, x1, x2)
Wd <- data.frame(x1, x2)
fit <- lm(y ~ factor(a) + x1 + x2, df)
fitb <- glm(yb ~ factor(a) + x1, binomial, df)
g <- sapply(0:2, function(k) fitted(glm(I(a == k) ~ x1 + x2, binomial, df)))
g <- g / rowSums(g)
Q <- sapply(0:2, function(k) predict(fit, transform(df, a = k)))
Qb <- sapply(0:2, function(k) predict(fitb, transform(df, a = k), "response"))
out <- character()
for (k in 0:2) for (v in c("y", "yb")) {
  q <- if (v == "y") Q else Qb
  r <- tmle(Y = df[[v]], A = as.integer(a == k), W = Wd,
    Q = cbind(q[, (k + 1) %% 3 + 1], q[, k + 1]), g1W = g[, k + 1],
    family = if (v == "y") "gaussian" else "binomial",
    gbound = c(.025, .975), alpha = .9995)
  out <- c(out, sprintf("%s,%d,%.17g,%.17g", v, k, r$estimates$EY1$psi,
    sqrt(r$estimates$EY1$var.psi)))
}
colnames(g) <- paste0("g", 0:2); colnames(Q) <- paste0("q", 0:2)
colnames(Qb) <- paste0("qb", 0:2)
write.csv(cbind(df, signif(g, 12), signif(Q, 12), signif(Qb, 12)),
  "tmle_tsm.csv", row.names = FALSE)
writeLines(c("outcome,level,estimate,se", out), "tmle_tsm_r.csv")
cat(as.character(packageVersion("tmle")), R.version.string, "\n")
