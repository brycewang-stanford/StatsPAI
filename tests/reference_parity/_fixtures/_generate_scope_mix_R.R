# Reference numbers for test_scope_multilevel_parity.py (lme4, lmerTest).
# Rscript _generate_scope_mix_R.R   (from this directory)
suppressMessages({library(lme4); library(lmerTest); library(jsonlite)})
d <- read.csv("scope_mix_data.csv")
v <- function(p) as.character(packageVersion(p))
out <- list(meta = list(R = R.version.string, lme4 = v("lme4"), lmerTest = v("lmerTest"),
                        pbkrtest = v("pbkrtest")))
ctl <- lmerControl(optimizer = "bobyqa", optCtrl = list(rhobeg = 0.2, rhoend = 1e-10, maxfun = 1e5))
forms <- list(ri = y ~ x + z + (1 | sch), un = y ~ x + z + (1 + x | sch),
              di = y ~ x + z + (1 + x || sch), n3 = y ~ x + z + (1 | sch / cls),
              cr = y ~ x + z + (1 | rater) + (1 | sch))
fits <- list()
for (f in names(forms)) for (reml in c(TRUE, FALSE)) {
  m <- lme4::lmer(forms[[f]], d, REML = reml, control = ctl)
  b <- fixef(m); se <- sqrt(diag(as.matrix(vcov(m))))
  ci <- confint(m, method = "Wald", parm = "beta_")
  vc <- as.data.frame(VarCorr(m))
  fits[[paste("lmer", f, if (reml) "reml" else "ml", "oim", sep = ".")]] <-
    list(b = unname(b), se = unname(se), p = unname(2 * pnorm(-abs(b / se))),
         lo = unname(ci[, 1]), hi = unname(ci[, 2]), ll = as.numeric(logLik(m)),
         vc = vc$vcov, vcname = paste(vc$grp, vc$var1, vc$var2))
  if (reml) {
    mt <- lmerTest::lmer(forms[[f]], d, REML = TRUE, control = ctl)
    s <- summary(mt, ddf = "Kenward-Roger")$coefficients
    q <- qt(0.975, s[, "df"])
    fits[[paste("lmer", f, "reml.kroger", sep = ".")]] <-
      list(b = unname(s[, 1]), se = unname(s[, 2]), df = unname(s[, 3]), p = unname(s[, 5]),
           lo = unname(s[, 1] - q * s[, 2]), hi = unname(s[, 1] + q * s[, 2]))
  }
}
# glmer: the exact AGHQ likelihood (modes recomputed at every parameter value).
# vcov() is a coarse finite-difference Hessian, so the standard errors are
# taken from numDeriv::hessian of glmer's own deviance function.
gctl <- glmerControl(optimizer = "bobyqa", optCtrl = list(rhobeg = 0.02, rhoend = 1e-10, maxfun = 1e5),
                     tolPwrss = 1e-13, check.conv.grad = "ignore")
gl <- list(ri.q3 = list(yb ~ x + z + (1 | sch), 3), ri.q5 = list(yb ~ x + z + (1 | sch), 5),
           ri.q7 = list(yb ~ x + z + (1 | sch), 7), ri.q10 = list(yb ~ x + z + (1 | sch), 10),
           ri.q15 = list(yb ~ x + z + (1 | sch), 15),
           ri.laplace = list(yb ~ x + z + (1 | sch), 1),
           un.laplace = list(yb ~ x + z + (1 + x | sch), 1),
           di.laplace = list(yb ~ x + z + (1 + x || sch), 1))
for (g in names(gl)) {
  m <- glmer(gl[[g]][[1]], d, family = binomial, nAGQ = gl[[g]][[2]], control = gctl)
  dev <- update(m, devFunOnly = TRUE)
  par <- c(getME(m, "theta"), fixef(m))
  polish <- nlminb(unname(par), dev, control = list(rel.tol = 1e-15, x.tol = 1e-12))
  if (polish$objective < dev(unname(par))) par <- polish$par
  par <- unname(par)
  V <- solve(numDeriv::hessian(dev, par) / 2)
  k <- length(par) - 2:0
  b <- par[k]; se <- sqrt(diag(V))[k]
  fits[[paste("glmer", g, "oim", sep = ".")]] <-
    list(b = b, se = se, p = 2 * pnorm(-abs(b / se)), lo = b - qnorm(0.975) * se,
         hi = b + qnorm(0.975) * se, theta = par[-k])
}
out$fits <- fits
write(toJSON(out, digits = 17, na = "null"), "scope_mix_R.json")
