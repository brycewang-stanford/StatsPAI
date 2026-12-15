# R references for sp.meglm / sp.mixed / sp.meologit: glmmTMB (joint Laplace),
# lme4 (predictions, conditional variances), marginaleffects, ordinal::clmm2.
# Run from this directory: Rscript _generate_glmm_multilevel_R.R
suppressPackageStartupMessages({
  library(lme4); library(glmmTMB); library(ordinal); library(jsonlite)
  library(marginaleffects)
})
d <- read.csv("glmm_multilevel_data.csv")
d$ysum <- d$ycnt * (1 + d$rater %% 3)  # outcomes with rater effects
d$ycon2 <- d$ycon + 0.3 * (d$rater %% 3)
for (v in c("cl", "sub", "rater", "f")) d[[v]] <- factor(d[[v]])
ver <- function(p) as.character(packageVersion(p))
out <- list(`_R` = R.version.string, `_glmmTMB` = ver("glmmTMB"), `_lme4` = ver("lme4"),
            `_ordinal` = ver("ordinal"), `_marginaleffects` = ver("marginaleffects"))

# --- joint Laplace approximation -------------------------------------------
tmb <- function(form, family) {
  ctl <- glmmTMBControl(optCtrl = list(iter.max = 2000, eval.max = 2000,
                                       rel.tol = 1e-15, x.tol = 1e-13))
  m <- glmmTMB(form, data = d, family = family, control = ctl)
  V <- vcov(m, full = TRUE)
  th <- m$fit$par[names(m$fit$par) == "theta"]
  k <- which(names(m$fit$par) == "theta")
  list(ll = as.numeric(logLik(m)), b = as.list(fixef(m)$cond),
       se = as.list(sqrt(diag(V))[seq_along(fixef(m)$cond)]),
       var = unname(exp(2 * th)), se_var = unname(2 * exp(2 * th) * sqrt(diag(V))[k]),
       terms = names(ranef(m)$cond))
}
out$tmb_cr_logit <- tmb(ycr ~ x + grp + (1 | rater) + (1 | cl), binomial())
out$tmb_cr_pois <- tmb(ysum ~ x + grp + (1 | rater) + (1 | cl), poisson())
out$tmb_n3_logit <- tmb(ybin ~ x + grp + (1 | cl) + (1 | cl:sub), binomial())

# --- predictions with the random effects and their standard errors ---------
new <- d[c(1:6, 200:203), ]
new$cl <- as.character(new$cl)
new$cl[9:10] <- "999"  # a group that is not in the sample
pack <- function(m, type) {
  p <- predict(m, newdata = new, re.form = NULL, allow.new.levels = TRUE,
               se.fit = TRUE, type = type)
  q <- predict(m, newdata = new, re.form = NA, se.fit = TRUE, type = type)
  me <- as.data.frame(predictions(m, newdata = d[1:6, ], re.form = NULL, type = type))
  m0 <- as.data.frame(predictions(m, newdata = d[1:6, ], re.form = NA, type = type))
  list(fit = unname(p$fit), se = unname(p$se.fit), fit_fixed = unname(q$fit),
       me_fit = me$estimate, me_se = me$std.error, me_se_marginal = m0$std.error)
}
modes <- function(m, g) {
  r <- ranef(m, condVar = TRUE)[[g]]
  pv <- attr(r, "postVar")
  list(b = unname(as.matrix(r)), sd = t(apply(pv, 3, function(a) sqrt(diag(as.matrix(a))))))
}
lc <- lmerControl(optimizer = "bobyqa", optCtrl = list(rhoend = 1e-11, maxfun = 1e5))
# the default tolPwrss = 1e-7 stops 2e-3 short of the maximum of gl1
gc <- glmerControl(optimizer = "bobyqa", tolPwrss = 1e-13,
                   optCtrl = list(rhobeg = 1e-2, rhoend = 1e-10, maxfun = 1e5))
lm1 <- lmer(ycon ~ x + f + (1 + x | cl), d, control = lc)
lm2 <- lmer(ycon2 ~ x * grp + (1 | cl) + (1 | rater), d, control = lc)
gl1 <- glmer(ybin ~ x + f + (1 + x | cl), d, binomial(), control = gc)
gl2 <- glmer(ycnt ~ x + grp + (1 | cl), d, poisson(), control = gc)
for (nm in c("lm1", "lm2", "gl1", "gl2")) {
  m <- get(nm)
  V <- as.matrix(vcov(m, use.hessian = FALSE))
  e <- list(formula = paste(deparse(formula(m)), collapse = ""), ll = as.numeric(logLik(m)),
            b = as.list(fixef(m)), se_conditional = unname(sqrt(diag(V))),
            link = pack(m, if (nm %in% c("lm1", "lm2")) "response" else "link"),
            modes = modes(m, "cl"))
  if (nm %in% c("gl1", "gl2")) e$response <- pack(m, "response")
  out[[paste0("lme4_", nm)]] <- e
}

# --- ordinal models with scale and nominal effects (clmm2) ------------------
d$y4 <- factor(d$yop, ordered = TRUE)
d$y5 <- factor(d$yord, ordered = TRUE)
pk <- function(m) {
  s <- sqrt(diag(solve(m$Hessian)))
  list(ll = as.numeric(m$logLik), coef = as.list(m$coefficients), se = unname(s),
       sd = unname(m$stDev))
}
cc <- clmm2.control(gradTol = 1e-9, maxIter = 500, innerCtrl = "noWarn")
out$clmm2_scale_probit <- pk(clmm2(y4 ~ x + grp, scale = ~ w, random = cl, data = d,
  link = "probit", Hess = TRUE, nAGQ = 25, control = cc))
out$clmm2_scale_logit <- pk(clmm2(y5 ~ x + grp, scale = ~ w, random = cl, data = d,
  link = "logistic", Hess = TRUE, nAGQ = 25, control = cc))
out$clmm2_nominal_logit <- pk(clmm2(y5 ~ x, nominal = ~ grp, random = cl, data = d,
  link = "logistic", Hess = TRUE, nAGQ = 25, control = cc))
out$clmm2_both_probit <- pk(clmm2(y4 ~ x, scale = ~ w, nominal = ~ grp, random = cl,
  data = d, link = "probit", Hess = TRUE, nAGQ = 25, control = cc))
writeLines(toJSON(out, digits = 15, auto_unbox = TRUE, pretty = TRUE), "glmm_multilevel_R.json")
