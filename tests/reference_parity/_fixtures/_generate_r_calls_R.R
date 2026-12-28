# One line of R per model, for the translations of sp.from_r: every
# coefficient and standard error R prints. Run from this directory:
#   Rscript _generate_r_calls_R.R
suppressPackageStartupMessages({
  library(fixest); library(lme4); library(MASS); library(survival)
  library(AER); library(pscl); library(estimatr); library(betareg)
  library(truncreg); library(nnet); library(sampleSelection)
  library(geepack); library(quantreg); library(plm)
})
setFixest_notes(FALSE); setFixest_nthreads(1)
df <- read.csv("stata_more_commands_data.csv")
df$tf <- factor(df$ord)
df$n10 <- 10
df$s10 <- pmin(df$cc, 10)
tight <- ', control = lmerControl(optimizer = "bobyqa", optCtrl = list(rhoend = 1e-10))'
calls <- c(
  'lmer(yy ~ x1 + x2 + (1 | grp), data = df)',
  'lmer(yy ~ x1 + (x1 | grp), data = df, REML = FALSE)',
  'lmer(yy ~ x1 + (1 + x1 | grp), data = df)',
  'lmer(yy ~ x1 + (x1 || grp), data = df)',
  'lmer(yy ~ x1 + (0 + x1 | grp), data = df)',
  'lmer(yy ~ x1 + factor(g) + (1 | grp), data = df)',
  'lmer(yy ~ x1 * x2 + I(x1^2) + (1 | grp), data = df)',
  'lmer(yy ~ x1 + (1 | sup/grp), data = df)',
  'lmer(yy ~ x1 + (1 | grp) + (1 | id), data = df)',
  'glmer(bb ~ x1 + x2 + (1 | grp), data = df, family = binomial)',
  'glmer(bb ~ x1 + factor(g) + (1 | grp), data = df, family = binomial(link = "probit"), nAGQ = 25)',
  'glmer(bb ~ x1 + (1 | grp), data = df, family = binomial("logit"), nAGQ = 9)',
  'glmer(bb ~ x1 + (x1 | grp), data = df, family = "binomial")',
  'glmer(cc ~ x1 + x2 + (1 | grp), data = df, family = poisson())',
  'glmer(cbind(s10, n10 - s10) ~ x1 + (1 | grp), data = df, family = binomial)',
  'glm.nb(nb ~ x1 + x2, data = df)',
  'glm.nb(nb ~ x1 + factor(g), data = df)',
  'polr(factor(ord) ~ x1 + factor(g), data = df, Hess = TRUE)',
  'polr(tf ~ x1 + x2, data = df, method = "probit", Hess = TRUE)',
  'multinom(ord ~ x1 + x2, data = df)',
  'survreg(Surv(t, event) ~ x1 + factor(g), data = df)',
  'survreg(Surv(t, event) ~ x1 + x2, data = df, dist = "lognormal")',
  'survreg(Surv(t, event) ~ x1 + x2, data = df, dist = "exponential")',
  'survreg(Surv(t, event) ~ x1 + x2, data = df, dist = "loglogistic")',
  'clogit(bb ~ x1 + x2 + strata(grp), data = df)',
  'tobit(yc ~ x1 + x2, data = df)',
  'tobit(yc ~ x1 + factor(g), left = 0, right = 3, data = df)',
  'truncreg(y ~ x1 + x2, data = subset(df, y > 0), point = 0, direction = "left")',
  'zeroinfl(nb ~ x1 | x2, data = df)',
  'zeroinfl(nb ~ x1, data = df)',
  'zeroinfl(nb ~ x1 + x2 | 1, data = df, dist = "negbin")',
  'zeroinfl(nb ~ x1 + factor(g) | x2, data = df)',
  'hurdle(nb ~ x1 | x2, data = df)',
  'hurdle(nb ~ x1 + x2, data = df, dist = "negbin")',
  'betareg(frac ~ x1 + x2, data = df)',
  'betareg(frac ~ x1 | x2, data = df, link = "probit")',
  'fepois(cc ~ x1 + x2 | grp, data = df)',
  'fepois(cc ~ x1 + x2 | grp, data = df, cluster = ~grp)',
  'fepois(cc ~ x1 | grp + g, data = df, vcov = "hetero")',
  'feglm(bb ~ x1 + x2 | sup, data = df, family = binomial)',
  'feglm(bb ~ x1 + x2 | sup, data = df, family = "logit", cluster = ~grp)',
  'lm_robust(yy ~ x1 + factor(g), data = df)',
  'lm_robust(yy ~ x1 + x2, data = df, se_type = "HC1")',
  'lm_robust(yy ~ x1 + x2, data = df, se_type = "stata")',
  'lm_robust(yy ~ x1 + x2, data = df, se_type = "classical")',
  'lm_robust(yy ~ x1 + x2, data = df, clusters = grp)',
  'lm_robust(yy ~ x1 + x2, data = df, clusters = grp, se_type = "stata")',
  'lm_robust(yy ~ x1 + x2, data = df, clusters = grp, se_type = "CR0")',
  'lm_robust(yy ~ x1 + x2, data = df, weights = t)',
  'iv_robust(yy ~ x1 + x2 | x2 + frac, data = df)',
  'iv_robust(yy ~ x1 + x2 | x2 + frac, data = df, se_type = "HC1")',
  'iv_robust(yy ~ x1 + x2 | x2 + frac, data = df, clusters = grp)',
  'geeglm(yy ~ x1 + x2, id = grp, data = df, corstr = "exchangeable")',
  'geeglm(bb ~ x1, id = grp, data = df, family = binomial("logit"))',
  'heckit(sel ~ x1 + frac, ys ~ x1, data = df)',
  'selection(sel ~ x1 + frac, ys ~ x1, data = df)',
  'rq(yy ~ x1 + x2, data = df)',
  'rq(yy ~ x1 + factor(g), tau = 0.25, data = df)',
  'plm(yy ~ x1 + x2, data = df, index = c("grp", "ti"), model = "within", effect = "twoways")',
  'plm(yy ~ x1 + x2, data = df, index = c("grp", "ti"), model = "within")',
  'plm(yy ~ x1 + x2, data = df, index = c("grp", "ti"), model = "random")',
  'plm(yy ~ x1 + x2, data = df, index = c("grp", "ti"), model = "pooling")',
  'plm(yy ~ x1 + x2, data = df, index = c("grp", "ti"), model = "between")',
  'lm(yy ~ x1 * x2 + factor(g), data = df)',
  'lm(yy ~ x1 + I(x1^2), data = df, weights = t)',
  'glm(yy ~ x1 + x2, data = df)',
  'glm(yy ~ x1 + x2, data = df, weights = t)',
  'glm(bb ~ x1 + factor(g), data = df, family = binomial)',
  'glm(bb ~ x1 + x2, data = df, family = binomial("probit"))',
  'glm(bb ~ x1 + x2, data = df, family = binomial(link = "cloglog"))',
  'glm(cc ~ x1 + x2, data = df, family = poisson)',
  'glm(cc ~ x1 + x2, data = df, family = poisson, weights = n10)',
  'glm(cc ~ x1 + x2, data = df, family = poisson, weights = t)',
  'glm(t ~ x1 + x2, data = df, family = Gamma(link = "log"))',
  'glm(t ~ x1, data = df, family = inverse.gaussian(link = "log"))',
  'glm(cc ~ x1 + x2, data = df, family = quasipoisson, weights = t)',
  'feols(yy ~ x1 + x2 | grp, data = df, vcov = "iid")',
  'feols(yy ~ x1 | grp + ti, data = df, cluster = ~grp)',
  'feols(yy ~ x2 | grp | x1 ~ frac, data = df, vcov = "hetero")',
  'ivreg(yy ~ x1 + x2 | x2 + frac, data = df)',
  'coxph(Surv(t, event) ~ x1 + factor(g), data = df)',
  'coxph(Surv(t, event) ~ x1 * x2 + I(x1^2) + strata(g), data = df)',
  'coxph(Surv(t, event) ~ x1 + strata(g), data = df, ties = "breslow")',
  'glm(cc ~ x1 + x2, data = df, family = quasipoisson)',
  'glm(frac ~ x1 + x2, data = df, family = quasibinomial())'
)
df$ti <- (df$tt - 1) %% 12 + 1
df$ys <- ifelse(df$sel == 1, df$yy + sin(df$tt), NA)
write.csv(df[, c("tt", "ti", "ys", "s10")], "r_calls_extra.csv", row.names = FALSE)
estimates <- function(m) {
  if (inherits(m, "merMod")) {
    s <- coef(summary(m)); return(cbind(s[, 1], s[, 2]))
  }
  if (inherits(m, "multinom")) {
    b <- coef(m); se <- summary(m)$standard.errors
    n <- as.vector(outer(rownames(b), colnames(b), paste, sep = ":"))
    out <- cbind(as.vector(b), as.vector(se)); rownames(out) <- n; return(out)
  }
  if (inherits(m, c("lm_robust", "iv_robust")))
    return(cbind(m$coefficients, m$std.error))
  if (inherits(m, "fixest")) return(cbind(coef(m), se(m)))
  if (inherits(m, "rq")) {
    s <- summary(m, se = "nid")$coefficients; return(cbind(s[, 1], s[, 2]))
  }
  if (inherits(m, "selection")) {
    s <- coef(summary(m)); return(cbind(s[, 1], s[, 2]))
  }
  if (inherits(m, "tobit")) {
    s <- summary(m)$coefficients; return(cbind(s[, 1], s[, 2]))
  }
  if (inherits(m, "survreg")) {
    s <- summary(m)$table; return(cbind(s[, 1], s[, 2]))
  }
  if (inherits(m, "polr")) {
    s <- coef(summary(m)); return(cbind(s[, 1], s[, 2]))
  }
  if (inherits(m, "geeglm")) {
    s <- coef(summary(m)); out <- cbind(s[, 1], s[, 2])
    rownames(out) <- rownames(s); return(out)
  }
  b <- coef(m); v <- sqrt(diag(vcov(m)))
  cbind(b, v[seq_along(b)])
}
fmt <- function(x) ifelse(is.na(x), "", formatC(x, digits = 17, format = "g"))
out <- file("r_calls_R.csv", "w")
writeLines("call\tterm\tb\tse", out)
# R stops where the change is small; run on to the optimum, so that what is
# compared is the estimator and not the stopping rule
run <- c(
  "lmer" = tight,
  "glmer" = ', control = glmerControl(optimizer = "bobyqa", optCtrl = list(rhoend = 1e-10), tolPwrss = 1e-13)',
  "glm.nb" = ', control = glm.control(epsilon = 1e-14, maxit = 200)',
  "polr" = ', control = list(reltol = 1e-16, maxit = 1000)',
  "multinom" = ', trace = FALSE, reltol = 1e-18, abstol = 1e-14, maxit = 2000',
  "survreg" = ', control = survreg.control(rel.tolerance = 1e-13, maxiter = 100)',
  "tobit" = ', control = survreg.control(rel.tolerance = 1e-13, maxiter = 100)',
  "clogit" = ', control = coxph.control(eps = 1e-14, toler.chol = 1e-15)',
  "zeroinfl" = ', control = zeroinfl.control(reltol = 1e-15, maxit = 10000)',
  "hurdle" = ', control = hurdle.control(reltol = 1e-15, maxit = 10000)',
  "betareg" = ', control = betareg.control(fstol = 1e-13)',
  "truncreg" = ', method = "NR", tol = 1e-14, reltol = 0, gradtol = 1e-12',
  "fepois" = ', glm.tol = 1e-12, fixef.tol = 1e-10',
  "feglm" = ', glm.tol = 1e-12, fixef.tol = 1e-10',
  "geeglm" = ', control = geese.control(epsilon = 1e-13, maxit = 200)',
  "selection" = ', maxMethod = "NR", tol = 1e-14, reltol = 1e-15, gradtol = 1e-10',
  "coxph" = ', control = coxph.control(eps = 1e-14, toler.chol = 1e-15)',
  "glm" = ', control = glm.control(epsilon = 1e-14, maxit = 200)')
for (call in calls) {
  fn <- sub("\\(.*", "", call)
  extra <- if (fn %in% names(run)) run[[fn]] else ""
  full <- paste0(sub("\\)$", "", call), extra, ")")
  m <- tryCatch(suppressWarnings(suppressMessages(eval(parse(text = full)))),
                error = function(e) e)
  if (inherits(m, "error")) {
    writeLines(paste(call, "FAILED", conditionMessage(m), "", sep = "\t"), out); next
  }
  s <- tryCatch(suppressWarnings(estimates(m)), error = function(e) e)
  if (is.null(dim(s))) {
    writeLines(paste(call, "FAILED", class(m)[1], paste(class(s)), sep = "\t"), out); next
  }
  for (i in seq_len(nrow(s)))
    writeLines(paste(call, rownames(s)[i], fmt(s[i, 1]), fmt(s[i, 2]), sep = "\t"), out)
}
close(out)
