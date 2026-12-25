# Option values of the inference, sensitivity and weak-instrument functions
# (tests/reference_parity/test_option_values_infer_R_parity.py).
#
#   cd tests/reference_parity/_fixtures
#   R_LIBS=~/.statspai-rlib-pc-inference Rscript _generate_option_values_infer_R.R
#
# Writes option_values_infer.csv (simulated here, then read back, so both
# programs use the same bytes) and option_values_infer_R.json. The pair
# differences are inference_sens_pairs.csv of an
# older fixture. All packages run as black boxes.
suppressPackageStartupMessages({
  library(jsonlite); library(estimatr); library(sandwich); library(DOS2)
  library(ipd)
})
v <- function(p) as.character(packageVersion(p))
out <- list(meta = list(R = R.version.string, estimatr = v("estimatr"),
  sandwich = v("sandwich"), DOS2 = v("DOS2"), ipd = v("ipd")))

set.seed(20261225)
# blocks 1-8: pairs; 9-14: four units, one treated; 15-18: 28 units, half treated
bl <- c(rep(1:8, each = 2), rep(9:14, each = 4), rep(15:18, each = 28))
n <- length(bl)
d <- integer(n)
for (b in unique(bl)) {
  i <- which(bl == b); m <- if (b <= 14) 1 else length(i) / 2
  d[sample(i, m)] <- 1L
}
x1 <- rnorm(n) + 0.02 * bl; x2 <- runif(n); g <- sample(1:15, n, TRUE)
h <- sample(1:9, n, TRUE)
z1 <- rnorm(n); z2 <- rnorm(n); z3 <- rbinom(n, 1, 0.4); u <- rnorm(n)
w <- 0.3 * z1 + 0.2 * z2 - 0.3 * z3 + 0.4 * x1 + 0.6 * u + rnorm(n) * (1 + 0.4 * abs(z1))
y <- 1 + 0.6 * d + 0.5 * x1 - 0.4 * x2 + 0.1 * bl + 0.5 * w + u + rnorm(n, sd = 0.5)
f <- y + rnorm(n, 0.2, 0.7)
D <- data.frame(id = 1:n, bl, big = as.integer(bl >= 15), d, x1, x2, g, h, z1, z2, z3, w, y, f)
for (k in c("x1", "x2", "z1", "z2", "w", "y", "f")) D[[k]] <- round(D[[k]], 6)
write.csv(D, "option_values_infer.csv", row.names = FALSE)
D <- read.csv("option_values_infer.csv")

# ---- difference_in_means(blocks = ): hybrid blocks -------------------------
row <- function(r) c(r$coefficients[[1]], r$std.error[[1]], r$df[[1]],
                     r$p.value[[1]], r$conf.low[[1]], r$conf.high[[1]])
r <- difference_in_means(y ~ d, blocks = bl, data = D)
out$dim_hybrid <- list(design = r$design, row = row(r))
r <- difference_in_means(y ~ d, blocks = bl, data = subset(D, bl <= 14))
out$dim_small <- list(design = r$design, row = row(r))

# ---- lm_lin(blocks = ): the block regressions, weighted by block shares ----
B <- subset(D, big == 1); est <- va <- 0
for (b in unique(B$bl)) {
  s <- subset(B, bl == b)
  r <- lm_lin(y ~ d, covariates = ~ x1 + x2, data = s, se_type = "HC2")
  q <- nrow(s) / nrow(B)
  est <- est + q * coef(r)[["d"]]; va <- va + q^2 * r$std.error[["d"]]^2
}
out$lm_lin_blocks <- c(est, sqrt(va))

# ---- multiway_cluster_vcov(n_params = ): vcovCL of the dummy regression ----
m <- lm(y ~ d + x1 + factor(bl), D)
V <- vcovCL(m, cluster = D[, c("g", "h")], type = "HC1", multi0 = FALSE, fix = FALSE)
out$multiway <- list(V = unname(V[2:3, 2:3]), k = length(coef(m)))

# ---- ppi_ols(add_intercept = FALSE, target = ) -----------------------------
lab <- D$id %% 3 == 0
Xl <- as.matrix(D[lab, c("x1", "x2")]); Xu <- as.matrix(D[!lab, c("x1", "x2")])
p <- ppi_ols(Xl, matrix(D$y[lab]), matrix(D$f[lab]), Xu, matrix(D$f[!lab]))
out$ppi0 <- list(est = as.numeric(p$est), se = as.numeric(p$se))

# ---- ksmirnov(cdf = ) ------------------------------------------------------
ks <- function(...) { r <- ks.test(...); c(unname(r$statistic), r$p.value) }
for (e in c(TRUE, FALSE)) {
  out[[paste0("ks_normal_", e)]] <- ks(D$x1, "pnorm", 0.1, 1.1, exact = e)
  out[[paste0("ks_unif_", e)]] <- ks(D$x2, "punif", -0.1, 1.05, exact = e)
}

# ---- t statistics of the resampling procedures ------------------------------
fit <- function(o) lm(as.formula(paste(o, "~ d + x1")), D)
tt <- function(o, V) coef(fit(o))[["d"]] / sqrt(V(fit(o))[2, 2])
out$wy_t <- list(
  robust = sapply(c("y", "w", "f"), tt, function(m) vcovHC(m, type = "HC1")),
  nonrobust = sapply(c("y", "w", "f"), tt, vcov),
  cluster = sapply(c("y", "w", "f"), tt, function(m) vcovCL(m, cluster = D$g, type = "HC1")))

# ---- weak instruments: effective F with HC0 / HC1 / classical variances ----
fs <- lm(w ~ z1 + z2 + z3 + x1 + x2, D); zn <- c("z1", "z2", "z3")
Zt <- residuals(lm(cbind(z1, z2, z3) ~ x1 + x2, D)); Q <- crossprod(Zt)
b <- coef(fs)[zn]
for (t in c("HC0", "HC1", "const")) {
  Vp <- vcovHC(fs, type = t)[zn, zn]
  out[[paste0("feff_", t)]] <- drop(t(b) %*% Q %*% b) / sum(diag(Vp %*% Q))
}
dy <- D$y - 0.5 * D$w
a1 <- lm(dy ~ z1 + z2 + z3 + x1 + x2, D); a0 <- lm(dy ~ x1 + x2, D)
an <- anova(a0, a1)
out$ar_classic <- c(an$F[2], an$`Pr(>F)`[2])
bb <- coef(a1)[zn]
out$ar_HC1 <- drop(t(bb) %*% solve(vcovHC(a1, type = "HC1")[zn, zn], bb)) / 3

# ---- rosenbaum_gamma(exact = , estimates = , alternative = ) ----------------
df <- read.csv("inference_sens_pairs.csv")$diff
gam <- c(1, 1.25, 1.5, 2, 3)
# DOS2::senWilcoxExact assumes untied |d|: break the ties of the integers
set.seed(5); du <- df[df != 0][1:22]; du <- du + round(runif(22, -0.3, 0.3), 5)
out$pairs_untied <- du
out$wilcox_exact <- sapply(gam, function(g) as.numeric(senWilcoxExact(du, gamma = g))[1])
for (alt in c("greater", "less", "twosided")) {
  k <- lapply(gam, function(g) senWilcox(du, gamma = g, conf.int = TRUE, alternative = alt))
  out[[paste0("senwilcox_", alt)]] <- list(
    p = sapply(k, function(r) r$pval),
    est = t(sapply(k, function(r) as.numeric(r$estimate))),
    ci = t(sapply(k, function(r) as.numeric(r$ci))))
}
# ---- crosscut_test(alternative = "less"): y reversed ------------------------
r <- crosscut(D$x1, -D$y, ct = 0.25, gamma = 1.3)
out$crosscut_less <- r$output
r <- crosscut(D$x1, D$y, ct = 0.25, gamma = 1.3)
out$crosscut_greater <- r$output

write_json(out, "option_values_infer_R.json", digits = NA, auto_unbox = TRUE,
           null = "null", na = "null")
