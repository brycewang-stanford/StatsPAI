# R reference numbers for the classical tests, reliability, resampling and
# stacked-regression functions whose other reference is Stata.
# Run from the repository root:
#   Rscript tests/reference_parity/_fixtures/_generate_side_s4_classic.R
# Reads committed csv files only; writes side_s4_classic_R.csv (17 digits).
suppressMessages({
  library(car); library(sandwich); library(psych); library(DescTools)
  library(coin); library(bootstrap); library(randtests); library(lawstat)
})
fx <- "tests/reference_parity/_fixtures/"
keys <- character(0); vals <- character(0)
put <- function(k, v) {
  v <- as.numeric(unlist(v))
  if (length(v) > 1) k <- paste0(k, "[", seq_along(v) - 1, "]")
  keys <<- c(keys, k); vals <<- c(vals, sprintf("%.17g", v))
}
kk <- read.csv(paste0(fx, "kk_syllabus.csv"))
inf <- read.csv(paste0(fx, "inference_dec20.csv"))
ovb <- read.csv(paste0(fx, "misc_sens_ovb.csv"))

## ksmirnov ---------------------------------------------------------------
u <- kk[!is.na(kk$y) & !is.na(kk$f), ]
a <- u$y[u$f == 0]; b <- u$y[u$f == 1]
for (alt in c("two.sided", "less", "greater")) {
  t <- suppressWarnings(ks.test(a, b, alternative = alt, exact = FALSE))
  put(paste0("ks2.", alt), c(t$statistic, t$p.value))
}
ia <- inf$y[inf$d == 0]; ib <- inf$y[inf$d == 1]
t <- ks.test(ia, ib, exact = TRUE); put("ks2.exact", c(t$statistic, t$p.value))
for (alt in c("two.sided", "less", "greater")) {
  t <- suppressWarnings(ks.test(u$y, "pnorm", 50, 10, alternative = alt, exact = FALSE))
  put(paste0("ks1.", alt), c(t$statistic, t$p.value))
}
## kwallis, ranksum, robvar, spearman, median -------------------------------
g3 <- kk[!is.na(kk$y) & !is.na(kk$g), ]; g3$g <- factor(g3$g)
t <- kruskal.test(y ~ g, g3); put("kw", c(t$statistic, t$parameter, t$p.value))
t <- suppressWarnings(wilcox.test(a, b, exact = FALSE, correct = FALSE))
put("rs", c(t$statistic, t$p.value))
t <- coin::wilcox_test(y ~ factor(f), u); put("rs.coin_z", coin::statistic(t))
for (cc in c("mean", "median")) {
  t <- leveneTest(g3$y, g3$g, center = cc)
  put(paste0("robvar.", cc), c(t[1, 2], t[1, 3], t[1, 1], t[2, 1]))
}
t <- leveneTest(g3$y, g3$g, center = mean, trim = 0.1)
put("robvar.trim", c(t[1, 2], t[1, 3]))
# Stata's W10 centre: mean of the values from the 10th to the 90th percentile
# (type-2 quantiles), handed to leveneTest as a function
trim2 <- function(v, ...) {
  q <- quantile(v, c(.1, .9), type = 2); mean(v[v >= q[1] & v <= q[2]])
}
t <- leveneTest(g3$y, g3$g, center = trim2)
put("robvar.trim2", c(t[1, 2], t[1, 3]))
t <- suppressWarnings(cor.test(kk$x1, kk$y, method = "spearman", exact = FALSE))
put("spearman", c(t$estimate, t$p.value))
t <- median(g3$y)
q <- chisq.test(table(g3$y > t, g3$g), correct = FALSE)
put("median", c(q$statistic, q$parameter, q$p.value))
q <- coin::median_test(y ~ g, g3)
put("median.coin", c(coin::statistic(q), nrow(g3)))
g2 <- g3[g3$g != 3, ]; t <- median(g2$y)
q <- chisq.test(table(g2$y > t, g2$g)[, 1:2], correct = FALSE)
put("median2", c(q$statistic, q$p.value))
q <- chisq.test(table(g2$y > t, g2$g)[, 1:2], correct = TRUE)
put("median2.yates", c(q$statistic, q$p.value))

## cronbach_alpha -----------------------------------------------------------
al <- read.csv(paste0(fx, "estopt_alpha.csv"))[, c("i1", "i2", "i3", "i4")]
cc <- al[complete.cases(al), ]
t <- suppressWarnings(psych::alpha(cc, check.keys = FALSE, warnings = FALSE))
put("alpha", c(t$total$raw_alpha, t$total$std.alpha, t$total$average_r))
put("alpha.drop", t$alpha.drop$raw_alpha)
put("alpha.drop_std", t$alpha.drop$std.alpha)
put("alpha.item_test", t$item.stats$raw.r)
put("alpha.item_rest", t$item.stats$r.drop)

## loneway, moulton -----------------------------------------------------------
an <- anova(lm(y ~ factor(g), inf)); G <- length(unique(inf$g)); n <- nrow(inf)
ng <- as.numeric(table(inf$g)); n0 <- (n - sum(ng^2) / n) / (G - 1)
put("lw.F", c(an[1, 4], an[1, 5], an[1, 2], an[2, 2]))
icc1 <- function(v, id) {
  s <- anova(lm(v ~ factor(id)))[, 3]
  m <- as.numeric(table(id)); k <- (length(v) - sum(m^2) / length(v)) / (length(m) - 1)
  (s[1] - s[2]) / (s[1] + (k - 1) * s[2])
}
put("lw.icc", icc1(inf$y, inf$g))
m <- min(ng); bal <- do.call(rbind, lapply(split(inf, inf$g), function(z) z[1:m, ]))
wide <- t(sapply(split(bal$y, bal$g), identity))
t <- psych::ICC(wide, lmer = FALSE, alpha = 0.05)$results
put("lw.bal", c(m, unlist(t[1, c("ICC", "F", "df1", "df2", "p", "lower bound", "upper bound")])))
f <- lm(y ~ x + w, inf)
rx <- resid(lm(x ~ w, inf)); rw <- resid(lm(w ~ x, inf))
rho <- c(icc1(resid(f), inf$g), icc1(rx, inf$g), icc1(rw, inf$g))
fac <- 1 + (var(ng) / mean(ng) + mean(ng) - 1) * rho[2:3] * rho[1]
put("moulton.rho", rho)
put("moulton.se", sqrt(diag(vcov(f)))[2:3] * sqrt(fac))

## runtest ------------------------------------------------------------------
t <- DescTools::RunsTest(inf$y > median(inf$y), exact = FALSE, correct = FALSE)
put("runs", c(t$statistic, t$p.value))
t <- DescTools::RunsTest(inf$y > median(inf$y), exact = FALSE, correct = TRUE)
put("runs.cc", c(t$statistic, t$p.value))
t <- randtests::runs.test(inf$y, threshold = 0)
put("runs.zero", c(t$statistic, t$p.value, t$runs))

## jackknife ------------------------------------------------------------------
t <- bootstrap::jackknife(1:n, function(i) cor(inf$y[i], inf$x[i]))
put("jack", c(t$jack.se, t$jack.bias)); put("jack.reps5", t$jack.values[1:5])
th <- cor(inf$y, inf$x)
put("jack.mse", sqrt((n - 1) / n * sum((t$jack.values - th)^2)))
ids <- sort(unique(inf$g))
t <- bootstrap::jackknife(ids, function(i) with(inf[inf$g %in% i, ], cor(y, x)))
put("jack.cluster", c(t$jack.se, t$jack.bias))

## suest: influence functions of the separate fits, stacked -------------------
m1 <- lm(y ~ x, inf); m2 <- lm(y2 ~ x + w, inf)
psi <- cbind(estfun(m1) %*% bread(m1), estfun(m2) %*% bread(m2)) / n
put("suest.b", c(coef(m1), coef(m2)))
put("suest.V", crossprod(psi) * n / (n - 1))
pg <- rowsum(psi, inf$g)
put("suest.Vcl", crossprod(pg) * G / (G - 1))

## subgroup_analysis, ancova, negd ---------------------------------------------
ovb$x3 <- factor(ovb$x3)
lev <- levels(ovb$x3)
fi <- lm(y ~ 0 + x3 + x3:(d + x1 + x2), ovb)
for (v in c("hc1", "ols")) {
  V <- if (v == "hc1") function(m) vcovHC(m, type = "HC1") else function(m) vcov(m)
  mo <- lm(y ~ d + x1 + x2, ovb)
  put(paste0("sub.", v, ".overall"), c(coef(mo)["d"], sqrt(V(mo)["d", "d"])))
  est <- NULL
  for (l in lev) {
    s <- lm(y ~ d + x1 + x2, ovb[ovb$x3 == l, ])
    se <- sqrt(V(s)["d", "d"]); est <- rbind(est, c(coef(s)["d"], se))
    put(paste0("sub.", v, ".level", l),
        c(coef(s)["d"], se, coef(s)["d"] + c(-1, 1) * qt(.975, s$df.residual) * se))
  }
  mi <- lm(y ~ d * x3 + x1 + x2, ovb)
  put(paste0("sub.", v, ".n_levels"), length(lev))
  nm <- grep("^d:x3", names(coef(mi)), value = TRUE)
  h <- linearHypothesis(mi, paste(nm, "= 0"), vcov. = V(mi), test = "F")
  hc <- linearHypothesis(mi, paste(nm, "= 0"), vcov. = V(mi), test = "Chisq")
  put(paste0("sub.", v, ".F"), c(h[2, "F"], h[2, "Pr(>F)"], hc[2, "Chisq"], hc[2, "Pr(>Chisq)"]))
}
row5 <- function(m, V, df, nm) {
  se <- sqrt(V[nm, nm]); b <- coef(m)[nm]
  c(b, se, 2 * pt(-abs(b / se), df), b + c(-1, 1) * qt(.975, df) * se)
}
m <- lm(post ~ grp + pre + x2 + region, ovb)
put("ancova.hc1", row5(m, vcovHC(m, type = "HC1"), m$df.residual, "grp"))
put("ancova.ols", row5(m, vcov(m), m$df.residual, "grp"))
put("ancova.cl", row5(m, vcovCL(m, ovb$cl, type = "HC1"), length(unique(ovb$cl)) - 1, "grp"))
m <- lm(post ~ grp + pre, ovb)
put("negd.hc1", row5(m, vcovHC(m, type = "HC1"), m$df.residual, "grp"))
put("negd.cl", row5(m, vcovCL(m, ovb$cl, type = "HC1"), length(unique(ovb$cl)) - 1, "grp"))
m <- lm(I(post - pre) ~ grp + x2, ovb)
put("negd.change", row5(m, vcovHC(m, type = "HC1"), m$df.residual, "grp"))

## summary_index --------------------------------------------------------------
si <- read.csv(paste0(fx, "summary_index_input.csv"))
zs <- function(cols, ref) {
  X <- as.matrix(si[, cols]); X[, 5] <- -X[, 5]
  sweep(sweep(X, 2, colMeans(X[ref, ], na.rm = TRUE)), 2, apply(X[ref, ], 2, sd, na.rm = TRUE), "/")
}
Y <- paste0("y", 1:5); M <- paste0("m", 1:5); ref <- si$treat %in% 0
sc <- function(v, r) (v - mean(v[r], na.rm = TRUE)) / sd(v[r], na.rm = TRUE)
idx <- function(k, v) put(paste0("si.", k), v)
Z <- zs(Y, ref)
idx("K_none", rowMeans(Z)); idx("K_ref", sc(rowMeans(Z), ref))
w <- colSums(solve(cov(Z, use = "complete")))   # all units, as swindex
wr <- colSums(solve(cov(Z[ref, ])))              # reference group only
idx("w_all", w); idx("w_ref", wr)
idx("A_norescale.all", Z %*% w / sum(w)); idx("A_norescale.ref", Z %*% wr / sum(wr))
idx("A_ref.all", sc(Z %*% w / sum(w), ref)); idx("A_ref.ref", sc(Z %*% wr / sum(wr), ref))
Zm <- zs(M, ref)
idx("K_miss_avail", rowMeans(Zm, na.rm = TRUE))
write.csv(data.frame(key = keys, value = vals), paste0(fx, "side_s4_classic_R.csv"),
          row.names = FALSE, quote = FALSE)
