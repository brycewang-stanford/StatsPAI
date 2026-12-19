#!/usr/bin/env Rscript
# R reference numbers for tests/reference_parity/test_inference_dec20_parity.py
#
# Reads inference_dec20.csv, inference_dec20_ppi.csv and
# inference_dec20_target.csv (written by
# _generate_inference_dec20_data.py) and writes inference_dec20_R.json with
# 17 significant digits. Run from the repository root:
#
#   R_LIBS=~/.statspai-rlib-pc-inference \
#     Rscript tests/reference_parity/_fixtures/_generate_inference_dec20_R.R
#
# Packages beyond base R: MASS, tseries, moments, DescTools, ggm, estimatr,
# boot, BSDA, ipd, clusterSEs, and generalize 0.1.3 from GitHub
# (benjamin-ackerman/generalize); their versions are written into the
# fixture. clusterSEs is GPL: it is run as a black box.

suppressMessages({
  library(jsonlite); library(MASS); library(tseries); library(moments)
  library(DescTools); library(ggm); library(estimatr); library(boot)
  library(BSDA); library(ipd); library(clusterSEs); library(generalize)
})
FIX <- "tests/reference_parity/_fixtures"
d <- read.csv(file.path(FIX, "inference_dec20.csv"))
n <- nrow(d)
out <- list()
pk <- c("MASS", "tseries", "moments", "DescTools", "ggm", "estimatr", "boot",
        "BSDA", "ipd", "clusterSEs", "generalize")
out$versions <- c(list(R = R.version.string),
                  setNames(lapply(pk, function(p) as.character(packageVersion(p))), pk))

htest <- function(h) list(
  statistic = unname(h$statistic), df = unname(h$parameter), p = h$p.value,
  ci = as.numeric(h$conf.int), estimate = unname(h$estimate),
  se = if (is.null(h$stderr)) NULL else h$stderr)
three <- function(f) list(two = htest(f("two.sided")), less = htest(f("less")),
                          greater = htest(f("greater")))

# ---------------------------------------------------------------- t tests
y0 <- d$y[d$d == 0]; y1 <- d$y[d$d == 1]
out$ttest <- list(
  one = three(function(a) t.test(d$y, mu = 1.5, alternative = a)),
  pooled = three(function(a) t.test(y0, y1, var.equal = TRUE, alternative = a)),
  welch = three(function(a) t.test(y0, y1, alternative = a)),
  paired = three(function(a) t.test(d$y, d$y2, paired = TRUE, alternative = a)),
  pooled90 = htest(t.test(y0, y1, var.equal = TRUE, conf.level = 0.90)))

# ------------------------------------------------------------ proportions
k <- sum(d$b); k0 <- sum(d$b[d$d == 0]); k1 <- sum(d$b[d$d == 1])
n0 <- sum(d$d == 0); n1 <- sum(d$d == 1)
out$prtest <- list(
  k = k, n = n, k0 = k0, n0 = n0, k1 = k1, n1 = n1,
  one = htest(prop.test(k, n, p = 0.4, correct = FALSE)),
  one_cc = htest(prop.test(k, n, p = 0.4, correct = TRUE)),
  two = htest(prop.test(c(k0, k1), c(n0, n1), correct = FALSE)),
  two_cc = htest(prop.test(c(k0, k1), c(n0, n1), correct = TRUE)))
out$bitest <- c(three(function(a) binom.test(k, n, p = 0.4, alternative = a)),
                list(p30 = htest(binom.test(k, n, p = 0.55))))

# ------------------------------------------------------------ variances
out$sdtest <- three(function(a) var.test(y0, y1, alternative = a))
out$ztest <- list(
  one = htest(z.test(d$y, mu = 1, sigma.x = 2)),
  two = htest(z.test(y0, y1, sigma.x = 2, sigma.y = 3)))

# ----------------------------------------------------- intervals (sp.ci)
bci <- function(m) as.numeric(BinomCI(k, n, method = m)[1, 2:3])
out$ci <- list(
  mean = as.numeric(t.test(d$y)$conf.int), mean_se = t.test(d$y)$stderr,
  mean90 = as.numeric(t.test(d$y, conf.level = 0.9)$conf.int),
  variance = as.numeric(VarCI(d$y)[2:3]),
  exact = bci("clopper-pearson"), wald = bci("wald"), wilson = bci("wilson"),
  agresti = bci("agresti-coull"), jeffreys = bci("jeffreys"))

# -------------------------------------------------------------- normality
sw <- shapiro.test(d$y); swx <- shapiro.test(d$x)
jb <- jarque.bera.test(d$y)
ag <- agostino.test(d$y); an <- anscombe.test(d$y)
out$swilk <- list(y = list(W = unname(sw$statistic), p = sw$p.value),
                  x = list(W = unname(swx$statistic), p = swx$p.value))
out$jarque_bera <- list(statistic = unname(jb$statistic), p = jb$p.value,
                        skewness = skewness(d$y), kurtosis = kurtosis(d$y))
out$sktest <- list(p_skew = ag$p.value, z_skew = unname(ag$statistic[2]),
                   p_kurt = an$p.value, z_kurt = unname(an$statistic[2]))

# ------------------------------------------------------------ correlation
ct <- cor.test(d$y, d$x); ct90 <- cor.test(d$y, d$x, conf.level = 0.9)
pc <- pcor(c("y", "x", "w", "d"), var(d))
pt <- pcor.test(pc, 2, n)
out$cor_test <- list(plain = htest(ct), ci90 = as.numeric(ct90$conf.int),
                     partial = list(r = pc, t = pt$tval, df = pt$df, p = pt$pvalue))

# ---------------------------------------------------------- Fisher exact
tb <- table(d$d, d$b)
sub <- d[1:60, ]
out$fisher_test <- list(
  two = htest(fisher.test(tb)), less = htest(fisher.test(tb, alternative = "less")),
  greater = htest(fisher.test(tb, alternative = "greater")),
  ci90 = as.numeric(fisher.test(tb, conf.level = 0.9)$conf.int),
  rxc_p = fisher.test(table(sub$r3, sub$c4), workspace = 2e7)$p.value)

# --------------------------------------------------------- Huber location
h15 <- huber(d$y); h2 <- huber(d$y, k = 2); h1 <- huber(d$y2, k = 1, tol = 1e-10)
out$huber_location <- list(k15 = h15, k2 = h2, k1_y2 = h1)

# ----------------------------------------------------- design-based ATE
dim_row <- function(m) list(estimate = unname(coef(m)), se = unname(m$std.error),
                            df = unname(m$df), ci = c(unname(m$conf.low), unname(m$conf.high)),
                            p = unname(m$p.value), design = m$design)
out$difference_in_means <- list(
  simple = dim_row(difference_in_means(y ~ d, data = d)),
  blocked = dim_row(difference_in_means(y ~ db, blocks = blk, data = d)),
  clustered = dim_row(difference_in_means(y ~ dc, clusters = g, data = d)),
  simple90 = dim_row(difference_in_means(y ~ d, data = d, alpha = 0.1)))

# ---------------------------------------------------- Ibragimov-Mueller
im <- cluster.im.glm(glm(y ~ x + w + d, data = d), d, ~g, report = FALSE,
                     return.vcv = TRUE)
im90 <- cluster.im.glm(glm(y ~ x + w + d, data = d), d, ~g, report = FALSE,
                       ci.level = 0.9)
out$ibragimov_mueller <- list(
  terms = rownames(im$p.values), estimate = unname(im$beta.bar),
  var_of_estimates = unname(diag(im$vcv.hat)), q = length(unique(d$g)),
  p = as.numeric(im$p.values), ci_lower = unname(im$ci[, 1]),
  ci_upper = unname(im$ci[, 2]), ci90_lower = unname(im90$ci[, 1]),
  ci90_upper = unname(im90$ci[, 2]))

# ------------------------------------------------------------- bootstrap
bd <- d[1:80, ]
stat <- function(data, i) cor(data$y[i], data$x[i])
set.seed(20261220)
bt <- boot(bd, stat, R = 999)
idx <- boot.array(bt, indices = TRUE) - 1L
bci_ <- boot.ci(bt, type = c("norm", "perc", "bca"), L = empinf(bt, type = "jack"))
out$bootstrap <- list(
  n = nrow(bd), t0 = bt$t0, se = sd(bt$t), bias = mean(bt$t) - bt$t0,
  type7 = as.numeric(quantile(bt$t, c(0.025, 0.975), type = 7)),
  normal = as.numeric(bci_$normal[2:3]), percent = as.numeric(bci_$percent[4:5]),
  bca = as.numeric(bci_$bca[4:5]), bca_ranks = as.numeric(bci_$bca[2:3]),
  replicates = as.numeric(bt$t), indices = idx)

# ------------------------------------------- prediction-powered inference
p <- read.csv(file.path(FIX, "inference_dec20_ppi.csv"))
l <- p[p$lab == 1, ]; u <- p[p$lab == 0, ]
Xl <- cbind(1, l$x1, l$x2); Xu <- cbind(1, u$x1, u$x2)
Yl <- matrix(l$y); fl <- matrix(l$f); fu <- matrix(u$f)
po <- ipd::ppi_ols(Xl, Yl, fl, Xu, fu)
out$ppi <- list(
  n = nrow(l), N = nrow(u),
  mean_ci = as.numeric(ipd::ppi_mean(Yl, fl, fu)),
  mean_ci90 = as.numeric(ipd::ppi_mean(Yl, fl, fu, alpha = 0.1)),
  mean_est = ipd::ppi_plusplus_mean_est(Yl, fl, fu, lhat = 1),
  mean_pp_est = ipd::ppi_plusplus_mean_est(Yl, fl, fu),
  ols_est = as.numeric(po$est), ols_se = as.numeric(po$se))

# ------------------------------------------------ transported effect (PATE)
tg <- read.csv(file.path(FIX, "inference_dec20_target.csv"))
st <- rbind(data.frame(y = d$y, d = d$d, x = d$x, w = d$w, trial = 1),
            data.frame(y = NA, d = NA, x = tg$x, w = tg$w, trial = 0))
gz <- suppressWarnings(generalize(outcome = "y", treatment = "d", trial = "trial",
                                  selection_covariates = c("x", "w"), data = st,
                                  method = "weighting"))
out$pate <- list(tate = gz$TATE$estimate, tate_se = gz$TATE$se,
                 sate = gz$SATE$estimate, n_trial = gz$n_trial, n_pop = gz$n_pop)

# --------------------------- front door: the plug-in formula from base R
# (no R package estimates it; these are the textbook expressions)
a_m <- unname(coef(lm(b ~ d, data = d))["d"])
t_m <- unname(coef(lm(y ~ b + d, data = d))["b"])
pm1 <- tapply(d$b, d$d, mean)                    # P(M = 1 | D)
pd1 <- mean(d$d)
cell <- tapply(d$y, list(d$d, d$b), mean)        # E[Y | D, M]
inner <- (1 - pd1) * cell["0", ] + pd1 * cell["1", ]
pearl <- (pm1["1"] - pm1["0"]) * (inner["1"] - inner["0"])
out$front_door <- list(
  additive = a_m * t_m, by_arm = unname(pearl),
  continuous = unname(coef(lm(w ~ x, data = d))["x"] *
                        coef(lm(y ~ w + x, data = d))["w"]))

writeLines(toJSON(out, digits = I(17), auto_unbox = TRUE, pretty = FALSE),
           file.path(FIX, "inference_dec20_R.json"))
cat("wrote inference_dec20_R.json\n")
