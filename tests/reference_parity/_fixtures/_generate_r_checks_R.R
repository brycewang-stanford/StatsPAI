# What R prints for the diagnostics, comparisons and curves that sp.from_r
# translates (agent/_translation/_r_checks.py). One row per call: the numbers of its
# result, separated by blanks. Run from this directory:
#   Rscript _generate_r_checks_R.R
suppressPackageStartupMessages({
  library(lmtest); library(car); library(plm); library(survival); library(metafor)
  library(sensemakr); library(glmnet); library(rdrobust); library(MASS)
})
full <- merge(read.csv("stata_more_commands_data.csv"), read.csv("r_calls_extra.csv"),
              by = "tt")
# the same data with six missing values in each of these columns
gaps <- full
for (i in 1:7) {
  column <- c("yy", "x1", "x2", "g", "t", "frac", "bb")[i]
  gaps[(seq(5, 215, by = 40) + 5 * i - 5), column] <- NA
}
more <- function(d) { d$fold <- (d$tt %% 5) + 1; d$vi <- d$frac^2; d }
frames <- list(full = more(full), gaps = more(gaps))
vif <- car::vif  # metafor has one too
test <- function(r) c(r$statistic, r$p.value)
tight <- glm.control(epsilon = 1e-14, maxit = 100)
exact <- nls.control(tol = 1e-8, minFactor = 1e-14, maxiter = 500)
read <- list(
  test = test,
  p = function(r) r$p.value,
  vif = function(r) r,
  lrtest = function(r) c(r$Chisq[2], r$Df[2], r[["Pr(>Chisq)"]][2]),
  anova = function(r) { r <- as.data.frame(r)[2, ]; k <- ncol(r)
    c(r[[k - 1]], r[[k]]) },
  phtest = function(r) c(r$statistic, r$parameter, r$p.value),
  tukey = function(r) t(r[[1]]),
  pairwise = function(r) r$p.value[!is.na(r$p.value)],
  adjusted = function(r) r,
  survfit = function(r) { s <- summary(r, times = c(1, 1.5, 2), extend = TRUE)
    rbind(s$surv, s$std.err, s$lower, s$upper) },
  survdiff = function(r) c(r$chisq, pchisq(r$chisq, length(r$n) - 1, lower = FALSE)),
  nls = function(r) t(coef(summary(r))[, 1:2]),
  rma = function(r) c(r$b, r$se, r$ci.lb, r$ci.ub, r$pval, r$tau2, r$QE),
  loess = function(r) c(fitted(r)[1:20],
    if (any(grepl("statistics", deparse(r$call)))) c(r$enp, r$s)),
  sensemakr = function(r) c(r$sensitivity_stats$rv_q, r$sensitivity_stats$rv_qa,
    r$sensitivity_stats$r2yd.x, t(as.matrix(r$bounds[, c("r2dz.x", "r2yz.dx",
      "adjusted_estimate", "adjusted_se", "adjusted_t")]))),
  rdbwselect = function(r) t(r$bws),
  glmnet = function(r) as.matrix(coef(r)),
  cvglmnet = function(r) c(r$lambda.min, r$lambda.1se))
calls <- list(
  test = c(
    "bptest(lm(yy ~ x1 + x2, data = d))",
    "bptest(yy ~ x1 + x2, data = d)",
    "bptest(lm(yy ~ x1 + x2, data = d), studentize = FALSE)",
    "bptest(lm(yy ~ x1 + x2 + factor(g), data = d))",
    "bptest(lm(yy ~ x1 + x2, data = d), ~ x1, data = d)",
    "bgtest(lm(yy ~ x1 + x2, data = d))",
    "bgtest(lm(yy ~ x1 + x2, data = d), order = 3)",
    "bgtest(yy ~ x1 + x2, 2, data = d)",
    "bgtest(lm(yy ~ x1, data = d), order = 2, type = \"F\")",
    "dwtest(lm(yy ~ x1 + x2, data = d))",
    "dwtest(lm(yy ~ x1 + x2, data = d), alternative = \"two.sided\")",
    "dwtest(yy ~ x1, alternative = \"less\", data = d)",
    "resettest(lm(yy ~ x1 + x2, data = d))",
    "resettest(lm(yy ~ x1 + x2, data = d), power = 2)",
    "resettest(lm(yy ~ x1 + x2, data = d), power = 2:4)",
    "resettest(yy ~ x1 + x2, power = 2:3, type = \"regressor\", data = d)",
    "ks.test(yy ~ bb, data = d, exact = FALSE)",
    "ks.test(d$x1, \"pnorm\", 0.2, 1.1, exact = FALSE)",
    "ks.test(d$x1, \"pnorm\", mean = 1, sd = 1.2, exact = TRUE)",
    "ks.test(d$x1, \"pnorm\")",
    "ks.test(d$frac, \"punif\", exact = FALSE)"),
  vif = "vif(lm(yy ~ x1 + x2 + frac, data = d))",
  lrtest = c(
    "lrtest(lm(yy ~ x1, data = d), lm(yy ~ x1 + x2, data = d))",
    paste("lrtest(glm(bb ~ x1, binomial, d, control = tight),",
          "glm(bb ~ x1 + x2 + factor(g), binomial, d, control = tight))"),
    "lrtest(glm(cc ~ 1, poisson, d), glm(cc ~ x1 + x2, poisson, d))",
    "lrtest(polr(factor(oo) ~ x1, d), polr(factor(oo) ~ x1 + x2, d))"),
  anova = c(
    "anova(lm(yy ~ x1, data = d), lm(yy ~ x1 + x2 + factor(g), data = d))",
    "anova(lm(yy ~ x1, data = d), lm(yy ~ x1 + x2, data = d), test = \"F\")",
    "anova(glm(cc ~ 1, poisson, d), glm(cc ~ x1 + x2, poisson, d), test = \"Chisq\")"),
  phtest = c(
    paste("phtest(plm(yy ~ x1 + x2, data = d, index = c(\"grp\", \"ti\")),",
          "plm(yy ~ x1 + x2, data = d, index = c(\"grp\", \"ti\"),",
          "model = \"random\"))"),
    "phtest(yy ~ x1 + x2, data = d, index = c(\"grp\", \"ti\"))"),
  tukey = c(
    "TukeyHSD(aov(yy ~ factor(g), data = d))",
    "TukeyHSD(aov(yy ~ factor(g), data = d), conf.level = 0.9)",
    "TukeyHSD(aov(yy ~ factor(g), data = d), \"factor(g)\")"),
  pairwise = c(
    "pairwise.t.test(d$yy, d$g)",
    "pairwise.t.test(d$yy, d$g, p.adjust.method = \"bonferroni\")",
    "pairwise.t.test(d$yy, d$g, \"none\")"),
  adjusted = c(
    "p.adjust(c(0.01, 0.04, 0.03, 0.2))",
    "p.adjust(c(0.01, 0.04, 0.03, 0.2), \"BH\")",
    "p.adjust(d$frac, method = \"hommel\")",
    "p.adjust(d$frac, method = \"BY\")"),
  survfit = c(
    "survfit(Surv(t, event) ~ 1, data = d)",
    "survfit(Surv(t, event) ~ factor(g), data = d)",
    "survfit(Surv(t, event) ~ bb, data = d, conf.type = \"log-log\", conf.int = 0.9)",
    "survfit(Surv(t, event) ~ 1, d, conf.type = \"plain\")",
    "survfit(Surv(t, event) ~ bb, data = d, weights = frac)",
    "survfit(Surv(t, event) ~ 1, data = d, cluster = grp)"),
  survdiff = c(
    "survdiff(Surv(t, event) ~ g, data = d)",
    "survdiff(Surv(t, event) ~ bb, data = d, rho = 1)",
    "survdiff(Surv(t, event) ~ bb + strata(g), data = d)"),
  nls = c(
    paste("nls(yy ~ a + b * x1 + exp(k * x2), d,",
          "start = list(a = 0, b = 1, k = 0.1), control = exact)"),
    paste("nls(yy ~ a + b * x1^2 + log(k + x2^2), data = d,",
          "start = c(a = 0, b = 1, k = 2), control = exact)"),
    paste("nls(yy ~ a + b * x1 + exp(k * x2), d, start = list(a = 0, b = 1, k = 0.1),",
          "weights = t, control = exact)")),
  rma = c(
    "rma(yy, vi, data = d)",
    "rma(yi = yy, sei = frac, data = d, method = \"DL\")",
    "rma(yy, vi, data = d, method = \"FE\")",
    "rma(yy, vi, data = d, method = \"ML\")",
    "rma(yy, vi, data = d, method = \"PM\", level = 90, control = list(tol = 1e-12))",
    "rma(yy, vi, data = d, test = \"knha\")"),
  loess = c(
    "loess(yy ~ x1, d)",
    "loess(yy ~ x1, data = d, span = 0.5, degree = 1)",
    "loess(yy ~ x1, d, family = \"symmetric\")",
    "loess(yy ~ x1, d, weights = t)",
    "loess(yy ~ x1, d, weights = t, control = loess.control(statistics = \"exact\"))",
    "loess(yy ~ x1 + x2, d, control = loess.control(surface = \"direct\"))"),
  sensemakr = c(
    paste("sensemakr(lm(yy ~ bb + x1 + x2, data = d), treatment = \"bb\",",
          "benchmark_covariates = \"x1\", kd = 1:3)"),
    paste("sensemakr(yy ~ bb + x1 + x2, data = d, treatment = \"bb\",",
          "benchmark_covariates = c(\"x1\", \"x2\"), kd = 1, ky = 2)")),
  rdbwselect = c(
    "rdbwselect(d$yy, d$x1)",
    "rdbwselect(y = d$yy, x = d$x1, c = 0.1, p = 2, kernel = \"uniform\")",
    "rdbwselect(d$yy, d$x1, all = TRUE)"),
  glmnet = c(
    "glmnet(as.matrix(d[, c(\"x1\", \"x2\", \"frac\")]), d$yy, lambda = c(0.3, 0.05))",
    "glmnet(cbind(d$x1, d$x2), d$yy, alpha = 0.5, lambda = 0.1)",
    paste("glmnet(as.matrix(d[, c(\"x1\", \"x2\")]), d$bb, family = \"binomial\",",
          "lambda = 0.02, thresh = 1e-14)")),
  cvglmnet = c(
    "cv.glmnet(as.matrix(d[, c(\"x1\", \"x2\", \"frac\")]), d$yy, foldid = d$fold)",
    paste("cv.glmnet(as.matrix(d[, c(\"x1\", \"x2\")]), d$bb, family = \"binomial\",",
          "alpha = 0.5, foldid = d$fold)")))
glmnet.control(fdev = 0)
run <- function(frame, kind, call) {
  d <<- frames[[frame]]
  r <- tryCatch(suppressWarnings(eval(parse(text = call))), error = function(e) NULL)
  if (is.null(r)) {  # two models on different rows, a matrix with missing values
    if (frame == "full") stop(call)
    return(NULL)
  }
  v <- as.vector(read[[kind]](r))
  data.frame(frame = frame, kind = kind, call = call, values =
    paste(formatC(v[!is.na(v)], digits = 17, format = "g"), collapse = " "))
}
out <- do.call(rbind, lapply(names(frames), function(frame)
  do.call(rbind, lapply(names(calls), function(kind)
    do.call(rbind, lapply(calls[[kind]], function(call) run(frame, kind, call)))))))
write.table(out, "r_checks_R.csv", sep = "\t", row.names = FALSE, qmethod = "double")
