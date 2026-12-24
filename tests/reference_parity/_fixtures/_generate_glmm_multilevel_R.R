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
# nlminb stops up to 1e-5 (relative) short of the maximum and vcov() is a
# finite-difference Hessian, so finish with Newton steps on TMB's own gradient
# and take the covariance from its (Richardson) derivative there.
tmb <- function(form, family) {
  m <- glmmTMB(form, data = d, family = family)
  gr <- m$obj$gr; p <- m$fit$par; nm <- names(p)
  hess <- function(p) {
    J <- sapply(seq_along(p), function(j) {
      D <- function(h) {
        e <- replace(0 * p, j, h)
        as.numeric(gr(p + e) - gr(p - e)) / (2 * h)
      }
      (4 * D(5e-4) - D(1e-3)) / 3
    })
    (J + t(J)) / 2
  }
  for (i in 1:4) p <- p - solve(hess(p), as.numeric(gr(p)))
  stopifnot(max(abs(gr(p))) < 1e-8)
  se <- sqrt(diag(solve(hess(p))))
  b <- which(nm == "beta"); k <- which(nm == "theta"); v <- exp(2 * p[k])
  names(p)[b] <- names(se)[b] <- names(fixef(m)$cond)
  list(ll = -as.numeric(m$obj$fn(p)), b = as.list(p[b]), se = as.list(se[b]),
       var = unname(v), se_var = unname(2 * v * se[k]), terms = names(ranef(m)$cond))
}
out$tmb_cr_logit <- tmb(ycr ~ x + grp + (1 | rater) + (1 | cl), binomial())
out$tmb_cr_pois <- tmb(ysum ~ x + grp + (1 | rater) + (1 | cl), poisson())
out$tmb_n3_logit <- tmb(ybin ~ x + grp + (1 | cl) + (1 | cl:sub), binomial())
# the models of the lme4 predictions below; with a random slope `var` is the
# first two elements of theta only and not compared
out$tmb_gl1 <- tmb(ybin ~ x + f + (1 + x | cl), binomial())
out$tmb_gl2 <- tmb(ycnt ~ x + grp + (1 | cl), poisson())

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
# the same fit with clmm2's other optimiser: the two stop 2e-6 apart
cn <- clmm2.control(method = "nlminb", gradTol = 1e-9, maxIter = 500, innerCtrl = "noWarn")
out$clmm2_nominal_logit_nlminb <- pk(clmm2(y5 ~ x, nominal = ~ grp, random = cl, data = d,
  link = "logistic", Hess = TRUE, nAGQ = 25, control = cn))
out$clmm2_both_probit <- pk(clmm2(y4 ~ x, scale = ~ w, nominal = ~ grp, random = cl,
  data = d, link = "probit", Hess = TRUE, nAGQ = 25, control = cc))
writeLines(toJSON(out, digits = 15, auto_unbox = TRUE, pretty = TRUE), "glmm_multilevel_R.json")
