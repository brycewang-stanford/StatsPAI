# R numbers for sp.fitstat / listcoef / mchange / countfit (other reference:
# SPost13), sp.contrast (Stata margins) and sp.standardize_coefs (Stata).
# Run from the repository root:
#   Rscript tests/reference_parity/_fixtures/_generate_side_s2_postest_R.R
# Reads committed csv files only; writes side_s2_postest_R.csv.
suppressMessages({
  library(MASS); library(pscl); library(DescTools); library(effectsize)
  library(marginaleffects); library(emmeans); library(sandwich)
  library(lm.beta); library(fixest); library(ivreg); library(ordinal)
})
source("tests/reference_parity/_fixtures/_side_s2_put.R")
# Richardson Jacobians: the default forward difference is good to 1e-6 only
options(marginaleffects_numDeriv = list(method = "Richardson"),
        marginaleffects_safe = FALSE)
glmctl <- glm.control(epsilon = 1e-15, maxit = 200)

## ---- fit statistics -----------------------------------------------------
d <- read.csv(paste0(fx, "ldv_margins_counts.csv"))
d$yb <- as.integer(d$y > 0); d$yo <- pmin(d$y, 3); d$yo_f <- factor(d$yo)
fits <- list(
  logit = glm(yb ~ x + z + f, binomial, d, control = glmctl),
  probit = glm(yb ~ x + z + f, binomial("probit"), d, control = glmctl),
  poisson = glm(y ~ x + factor(g), poisson, d, control = glmctl))
which_r2 <- c("McFadden", "McFaddenAdj", "CoxSnell", "Nagelkerke")
for (m in names(fits)) {
  f <- fits[[m]]
  put(paste0(m, ".ll"), logLik(f)); put(paste0(m, ".aic"), AIC(f)); put(paste0(m, ".bic"), BIC(f))
  put(paste0(m, ".r2"), PseudoR2(f, which_r2))
  if (m != "poisson")
    put(paste0(m, ".r2x"), PseudoR2(f, c("McKelveyZavoina", "Efron", "Tjur")))
  put(paste0(m, ".pr2"), suppressMessages(pscl::pR2(f)))
  a <- anova(update(f, . ~ 1), f, test = "LRT")
  put(paste0(m, ".lr"), c(a$Deviance[2], a$Df[2], a$`Pr(>Chi)`[2]))
}
cl <- clm(yo_f ~ x + z + f, data = d,
          control = clm.control(gradTol = 1e-12, maxIter = 200))
cl0 <- update(cl, . ~ 1)
put("ologit.ll", c(logLik(cl), logLik(cl0))); put("ologit.aic", AIC(cl)); put("ologit.bic", BIC(cl))
nb <- glm.nb(y ~ x + z + f, d, control = glm.control(epsilon = 1e-14, maxit = 500))
put("nbreg.ll", logLik(nb)); put("nbreg.aic", AIC(nb)); put("nbreg.bic", BIC(nb))
zc <- zeroinfl.control(reltol = 1e-15, maxit = 100000)
zip <- zeroinfl(y ~ x + f | z + x, d, control = zc)
zinb <- zeroinfl(y ~ x + f | z + x, d, dist = "negbin", control = zc)
for (m in c("zip", "zinb")) {
  put(paste0(m, ".ll"), logLik(get(m))); put(paste0(m, ".aic"), AIC(get(m)))
  put(paste0(m, ".bic"), BIC(get(m)))
}

## ---- listcoef -----------------------------------------------------------
sdx <- sapply(d[c("x", "z", "f")], sd)
for (m in c("logit", "probit")) {
  f <- fits[[m]]; s <- coef(summary(f))
  put(paste0("lc.", m), s[2:4, ])
  # effectsize "basic": the coefficient times the SD of its regressor
  put(paste0("lc.", m, ".bx"), standardize_parameters(f, method = "basic", ci = NULL)[2:4, 2])
  put(paste0("lc.", m, ".or"), standardize_parameters(f, method = "basic", exponentiate = TRUE, ci = NULL)[2:4, 2])
  # latent SD: Var(xb) plus the variance of the error
  sy <- sqrt(var(predict(f)) + if (m == "logit") pi^2 / 3 else 1)
  put(paste0("lc.", m, ".by"), coef(f)[2:4] / sy)
  put(paste0("lc.", m, ".bxy"), coef(f)[2:4] * sdx / sy)
}
put("lc.sdx", sdx)
d$yt <- pmax(0, 0.3 + 0.8 * d$x - 0.5 * d$z + 0.4 * d$f + (d$y - 1) / 2)
lmt <- lm(yt ~ x + z + f, d)
put("lc.regress.bxy", standardize_parameters(lmt, method = "basic", ci = NULL)$Std_Coefficient[2:4])
put("lc.regress.bxy2", lm.beta(lmt)$standardized.coefficients[2:4])

## ---- mchange ------------------------------------------------------------
cmp <- function(f, v, lo, hi) avg_comparisons(f, variables = setNames(list(data.frame(lo, hi)), v))
row <- function(r) c(r$estimate, r$std.error, r$statistic, r$p.value, r$conf.low, r$conf.high)
f <- fits$logit
for (v in c("x", "z")) {
  s <- sd(d[[v]]); w <- d[[v]]
  put(paste0("mc.", v, ".01"), row(avg_comparisons(f, variables = setNames(list(c(0, 1)), v))))
  put(paste0("mc.", v, ".c1"), row(cmp(f, v, w - .5, w + .5)))
  put(paste0("mc.", v, ".csd"), row(cmp(f, v, w - s / 2, w + s / 2)))
  put(paste0("mc.", v, ".range"), row(avg_comparisons(f, variables = setNames(list("minmax"), v))))
  put(paste0("mc.", v, ".me"), row(avg_slopes(f, variables = v, eps = 1e-4)))
  put(paste0("mc.", v, ".at"), row(comparisons(f, variables = setNames(list(1), v), newdata = "mean")))
}
put("mc.f", row(avg_comparisons(f, variables = list(f = c(0, 1)))))
p <- fits$poisson
put("mcp.x1", row(avg_comparisons(p, variables = list(x = 1))))
put("mcp.xsd", row(cmp(p, "x", d$x, d$x + sd(d$x))))
put("mcp.me", row(avg_slopes(p, variables = "x", eps = 1e-4)))
put("mco.x1", row(avg_comparisons(cl, variables = list(x = 1))))
put("mco.f", row(avg_comparisons(cl, variables = list(f = c(0, 1)))))

## ---- countfit -----------------------------------------------------------
pr <- glm(y ~ x + f, poisson, d, control = glmctl)
nn <- glm.nb(y ~ x + f, d, control = glm.control(epsilon = 1e-14, maxit = 500))
cf <- list(poisson = pr, nbreg = nn, zip = zip, zinb = zinb)
obs <- sapply(0:9, function(k) mean(d$y == k)); put("cf.obs", obs)
for (m in names(cf)) {
  q <- colMeans(predprob(cf[[m]], at = 0:9))[1:10]
  put(paste0("cf.", m, ".pred"), q)
  put(paste0("cf.", m, ".pearson"), nrow(d) * (obs - q)^2 / q)
  put(paste0("cf.", m, ".ic"), c(AIC(cf[[m]]), BIC(cf[[m]]), logLik(cf[[m]])))
}
vu <- function(a, b) {   # pscl::vuong prints; the raw statistic by its formula
  pa <- predprob(a)[cbind(seq_len(nrow(d)), d$y + 1)]
  pb <- predprob(b)[cbind(seq_len(nrow(d)), d$y + 1)]
  m <- log(pa / pb); sqrt(length(m)) * mean(m) / sd(m)
}
put("cf.vuong", c(vu(zip, pr), vu(zinb, nn)))
o <- capture.output(vuong(zip, pr)); put("cf.vuong_print", as.numeric(strsplit(trimws(sub("^Raw", "", o[grep("^Raw", o)])), " +")[[1]][1]))

## ---- contrast -----------------------------------------------------------
e <- read.csv(paste0(fx, "r2_postest_data.csv")); e$g <- factor(e$g); e$h <- factor(e$h)
ols <- lm(yl ~ g + x + z, e)
em <- emmeans(ols, "g", weights = "proportional")
tab <- function(k, r) { s <- summary(r, infer = TRUE)
  put(k, c(s$estimate, s$SE, s$t.ratio, s$p.value, s$lower.CL, s$upper.CL)) }
tab("ct.ols.r", contrast(em, "trt.vs.ctrl1", adjust = "none"))
tab("ct.ols.ar", contrast(em, "consec", adjust = "none"))
tab("ct.ols.r3", contrast(em, "trt.vs.ctrl", ref = 3, adjust = "none"))
wt <- as.numeric(table(e$g)) / nrow(e)
tab("ct.ols.gw", contrast(em, "eff", wts = wt, adjust = "none"))
tab("ct.robust.r", contrast(emmeans(ols, "g", weights = "proportional",
  vcov. = vcovHC(ols, "HC1")), "trt.vs.ctrl1", adjust = "none"))
int <- lm(yl ~ g * x + z, e)
tt <- function(k, r) put(k, c(r$estimate, r$std.error, r$statistic, r$p.value, r$conf.low, r$conf.high))
tt("ct.inter.r", avg_comparisons(int, variables = list(g = "reference"), df = df.residual(int)))
tt("ct.inter.ar", avg_comparisons(int, variables = list(g = "sequential"), df = df.residual(int)))
lg <- glm(yb ~ g + x + z, binomial, e, control = glmctl)
tt("ct.logit.r", avg_comparisons(lg, variables = list(g = "reference")))
tt("ct.logit.ar", avg_comparisons(lg, variables = list(g = "sequential")))
W <- diag(4) - matrix(wt, 4, 4)
tt("ct.logit.gw", avg_predictions(lg, variables = "g", hypothesis = W))

## ---- standardize_coefs --------------------------------------------------
v <- read.csv(paste0(fx, "ivreport_fx.csv")); xs <- c("x", "w1", "w2", "d")
o1 <- lm(y ~ x + w1 + w2 + d, v)
put("std.beta", lm.beta(o1)$standardized.coefficients[-1])
put("std.beta2", standardize_parameters(o1, method = "refit", ci = NULL)$Std_Coefficient[-1])
s <- v; for (k in c("y", xs)) s[[k]] <- (v[[k]] - mean(v[[k]])) / sd(v[[k]])
o2 <- lm(y ~ x + w1 + w2 + d, s)
put("std.robust.b", coef(o2)[-1]); put("std.robust.se", sqrt(diag(vcovHC(o2, "HC1")))[-1])
put("std.cluster.se", sqrt(diag(vcovCL(o2, s$region, type = "HC1")))[-1])
i2 <- ivreg(y ~ x + w1 + w2 + d | z + z2 + w1 + w2 + d, data = s)
put("std.iv.b", coef(i2)[-1]); put("std.iv.se", sqrt(diag(vcovCL(i2, s$region, type = "HC1")))[-1])
fe <- feols(y ~ x + w1 + w2 + d | fe, s, cluster = ~region)
put("std.fe.b", coef(fe)); put("std.fe.se", se(fe))
save_side("side_s2_postest_R.csv")
