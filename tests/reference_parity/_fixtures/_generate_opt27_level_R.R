# Reference numbers for tests/reference_parity/test_opt27_level_R_parity.py:
# the confidence intervals of about fifty functions at 90% and 99%, taken from
# the confidence-level argument of the R program that prints them. Every
# package is used as a black box. Run from the repository root:
#   Rscript tests/reference_parity/_fixtures/_generate_opt27_level_R.R
suppressMessages({library(jsonlite); library(survival)})
fx <- "tests/reference_parity/_fixtures"
num <- function(x) unname(as.numeric(x))
two <- function(m) lapply(split(as.matrix(m), seq_len(nrow(m))), num)
out <- list(); used <- "survival"
at <- function(f) list(`90` = f(0.90), `99` = f(0.99))
keep <- function(name, pkg, f) {
  used <<- union(used, pkg)
  out[[name]] <<- suppressMessages(suppressWarnings(at(f)))
}

# --------------------------------------------------------------- the data
set.seed(20261227)
n <- 420
g <- sample(1:14, n, TRUE, prob = c(8, 6, 5, 5, 4, 4, 3, 3, 2, 2, 1, 1, 1, 1))
u <- rnorm(14)[g]; e <- rnorm(n)
d <- data.frame(id = seq_len(n), g = g * 7 + 1, st = 1 + (g - 1) %% 4)
d$x1 <- rnorm(n) + 0.3 * u; d$x2 <- round(rexp(n), 2)
d$z1 <- rnorm(n); d$z2 <- 0.5 * d$z1 + rnorm(n)
d$e1 <- 0.25 * d$z1 + 0.15 * d$z2 + 0.3 * d$x1 + 0.6 * e + rnorm(n)
d$d <- rbinom(n, 1, plogis(0.4 * d$x1 - 0.2 * d$x2))
d$y <- 1 + 0.5 * d$d + 0.7 * d$x1 - 0.3 * d$x2 + 0.4 * d$e1 + u + e
d$w <- round(runif(n, 0.4, 3), 2)
d$b <- as.integer(-0.3 + 0.5 * d$x1 - 0.4 * d$x2 + 0.4 * d$d + rnorm(n) > 0)
d$cnt <- rnbinom(n, size = 1.4, mu = exp(0.5 + 0.4 * d$x1 - 0.2 * d$x2))
d$sel <- as.integer(0.3 + 0.8 * d$z1 + 0.4 * d$x1 + 0.7 * e + rnorm(n) > 0)
tt <- rweibull(n, 1.3, exp(1 - 0.4 * d$x1 - 0.3 * d$d))
cc <- rexp(n, 0.12); tc <- rexp(n, 0.10 * exp(0.3 * d$x2))
d$dur <- round(pmin(tt, cc, tc), 3) + 0.001
d$ev <- ifelse(cc <= pmin(tt, tc), 0L, ifelse(tt <= tc, 1L, 2L))
d$ord <- findInterval(0.6 * d$x1 - 0.4 * d$d + rlogis(n), c(-1, 0.5, 2))
d$score <- round(0.8 * d$b + rnorm(n), 1)              # ties
d$x2[c(5, 77, 210)] <- NA                              # and missing values
for (v in names(d)) if (is.double(d[[v]])) d[[v]] <- signif(d[[v]], 15)
write.csv(d, file.path(fx, "opt27_level.csv"), row.names = FALSE, na = "")
d <- read.csv(file.path(fx, "opt27_level.csv"))
cd <- d[complete.cases(d), ]

# ------------------------------------------------ classical and epidemiology
keep("bitest", "stats", function(l) binom.test(37, 120, 0.4, conf.level = l)$conf.int |> num())
keep("prtest", "stats", function(l)
  prop.test(c(37, 61), c(120, 133), correct = FALSE, conf.level = l)$conf.int |> num())
s2 <- split(d$y, d$d)
keep("sdtest", "stats", function(l) var.test(s2[[1]], s2[[2]], conf.level = l)$conf.int |> num())
keep("ztest", "DescTools", function(l)
  DescTools::ZTest(d$y, mu = 1, sd_pop = 1.7, conf.level = l)$conf.int |> num())
k3 <- table(findInterval(d$score, c(0, 1)), pmin(d$ord, 2))
keep("cohen_kappa", "vcd", function(l) num(confint(vcd::Kappa(k3), level = l)["Unweighted", ]))
keep("roc_curve", "pROC", function(l) num(pROC::ci.auc(
  pROC::roc(d$b, d$score, direction = "<", levels = 0:1, quiet = TRUE), conf.level = l))[c(1, 3)])
tests <- matrix(c(61, 9, 12, 88), 2, byrow = TRUE)
for (m in c("wilson", "exact")) local({
  mm <- m
  keep(paste0("diagnostic_test_", mm), "epiR", function(l) {
    s <- epiR::epi.tests(tests, method = mm, digits = 4, conf.level = l)$detail
    lapply(c(sensitivity = "se", specificity = "sp", ppv = "pv.pos", npv = "pv.neg"),
           function(k) num(s[s$statistic == k, c("lower", "upper")]))
  })
})
by2 <- as.table(matrix(c(41, 59, 22, 78), 2, byrow = TRUE))
keep("two_by_two", "epiR", function(l) {
  m <- epiR::epi.2by2(by2, method = "cohort.count", conf.level = l)$massoc.detail
  list(nnt = num(m$NNT.strata.wald), afe = num(m$AFRisk.strata.wald),
       paf = num(m$PAFRisk.strata.wald))
})
ev <- c(12, 30, 55, 41); pop <- c(1000, 1500, 1800, 700); std <- c(0.3, 0.3, 0.25, 0.15)
keep("direct_standardize", "epitools", function(l)
  num(epitools::ageadjust.direct(ev, pop, stdpop = std, conf.level = l)[c("lci", "uci")]))
ref <- c(20, 45, 80, 60); pref <- c(5000, 6000, 6500, 2500)
expected <- sum(ref / pref * pop)
keep("indirect_standardize", "stats", function(l)
  num(poisson.test(sum(ev), T = expected, conf.level = l)$conf.int))
keep("rmst", "survRM2", function(l) {
  r <- survRM2::rmst2(d$dur, as.integer(d$ev == 1), d$d, tau = 3, alpha = 1 - l)
  list(rmst1 = num(r$RMST.arm1$rmst[3:4]), rmst0 = num(r$RMST.arm0$rmst[3:4]),
       difference = num(r$unadjusted.result[1, 2:3]), ratio = num(r$unadjusted.result[2, 2:3]))
})
keep("finegray", "cmprsk", function(l) {
  m <- cmprsk::crr(cd$dur, cd$ev, as.matrix(cd[c("x1", "x2", "d")]), failcode = 1, cencode = 0, gtol = 1e-12, maxiter = 50)
  two(summary(m, conf.int = l)$conf.int[, 3:4])
})

# ------------------------------------------- meta-analysis, Mendelian randomisation
yi <- c(0.12, 0.35, -0.08, 0.41, 0.27, 0.90, 0.18, 0.66, 0.05, 0.31)
se <- c(0.10, 0.14, 0.12, 0.20, 0.09, 0.25, 0.07, 0.24, 0.05, 0.16)
mod <- c(1, 2, 0, 3, 2, 1, 4, 3, 1, 2)
for (m in c("DL", "REML")) for (h in c("z", "knha")) local({
  mm <- m; hh <- h
  keep(paste("meta_analysis", mm, hh, sep = "_"), "metafor", function(l) {
    r <- metafor::rma(yi, sei = se, method = mm, test = hh, level = 100 * l,
                      control = list(threshold = 1e-12, maxiter = 1000))
    num(c(r$ci.lb, r$ci.ub))
  })
  keep(paste("meta_regression", mm, hh, sep = "_"), "metafor", function(l) {
    r <- metafor::rma(yi, sei = se, mods = ~mod, method = mm, test = hh, level = 100 * l,
                      control = list(threshold = 1e-12, maxiter = 1000))
    two(cbind(r$ci.lb, r$ci.ub))
  })
})
keep("trim_and_fill", "metafor", function(l) {
  # trimfill() of metafor 5.0.1 prints a 95% interval whatever level the fit
  # has (ci.ub = b + 1.959964 se at level = 90); predict() honours the level
  r <- predict(metafor::trimfill(metafor::rma(yi, sei = se, method = "DL")), level = 100 * l)
  num(c(r$ci.lb, r$ci.ub))
})
bx <- c(0.11, 0.15, 0.09, 0.21, 0.18, 0.13, 0.25, 0.08, 0.16, 0.12, 0.19, 0.14)
bx2 <- c(0.03, -0.06, 0.08, 0.01, 0.10, -0.04, 0.02, 0.12, 0.05, -0.02, 0.07, 0.09)
by <- c(0.05, 0.13, -0.04, 0.11, 0.16, 0.01, 0.10, 0.12, 0.02, 0.03, 0.17, 0.05)
sx <- rep(c(0.010, 0.012, 0.015), 4); sy <- rep(c(0.021, 0.018, 0.030, 0.025), 3)
mr <- MendelianRandomization::mr_input(bx = bx, bxse = sx, by = by, byse = sy)
for (m in c("fixed", "random")) for (q in c("normal", "t-dist")) local({
  mm <- m; qq <- q
  keep(paste("mr_ivw", mm, sub("-dist", "", qq), sep = "_"), "MendelianRandomization", function(l) {
    r <- MendelianRandomization::mr_ivw(mr, model = mm, distribution = qq, alpha = 1 - l)
    num(c(r@CILower, r@CIUpper))
  })
})
for (q in c("normal", "t-dist")) local({
  qq <- q
  keep(paste0("mr_egger_", sub("-dist", "", qq)), "MendelianRandomization", function(l) {
    r <- MendelianRandomization::mr_egger(mr, distribution = qq, alpha = 1 - l)
    list(slope = num(c(r@CILower.Est, r@CIUpper.Est)), intercept = num(c(r@CILower.Int, r@CIUpper.Int)))
  })
})
mv <- MendelianRandomization::mr_mvinput(bx = cbind(bx, bx2), bxse = cbind(sx, sx), by = by, byse = sy)
keep("mr_multivariable", "MendelianRandomization", function(l) {
  r <- MendelianRandomization::mr_mvivw(mv, alpha = 1 - l)
  two(cbind(r@CILower, r@CIUpper))
})

# ---------------------------------------------------------- linear regression
keep("ancova", "stats", function(l) num(confint(lm(y ~ d + x1 + x2, d), "d", level = l)))
keep("lm_lin", "estimatr", function(l) {
  r <- estimatr::lm_lin(y ~ d, ~ x1 + x2, data = d, alpha = 1 - l)
  num(c(r$conf.low["d"], r$conf.high["d"]))
})
keep("lm_lin_cluster", "estimatr", function(l) {
  r <- estimatr::lm_lin(y ~ d, ~ x1 + x2, data = d, clusters = g, se_type = "CR2", alpha = 1 - l)
  num(c(r$conf.low["d"], r$conf.high["d"]))
})
ols <- lm(y ~ d + x1 + x2, cd)
keep("cr2_se", "clubSandwich", function(l) {
  r <- clubSandwich::conf_int(ols, vcov = "CR2", cluster = cd$g, level = l, test = "Satterthwaite")
  two(r[, c("CI_L", "CI_U")])
})
keep("hdfe_ols", "fixest", function(l) two(confint(
  fixest::feols(y ~ d + x1 + x2 | st, cd, vcov = ~g), level = l)))
keep("nlcom", "car", function(l) {
  r <- car::deltaMethod(ols, "x1/x2", level = l)
  num(r[1, 3:4])
})
tight <- glm.control(epsilon = 1e-14, maxit = 200)
keep("marginal_effects", "marginaleffects", function(l) {
  m <- glm(b ~ d + x1 + x2, binomial, cd, control = tight)
  how <- list(m, conf_level = l, numderiv = "richardson")
  row <- function(f, ...) {
    r <- do.call(getExportedValue("marginaleffects", f), c(how, list(...)))
    two(r[1:min(3, nrow(r)), c("conf.low", "conf.high")])
  }
  list(row("avg_comparisons", variables = "d"), row("avg_predictions"),
       row("avg_slopes", variables = "x1", eps = 1e-5),
       row("hypotheses", hypothesis = "x1 + x2 = 0")[1],
       row("comparisons", variables = "d", newdata = head(cd, 3)),
       row("slopes", variables = "x1", newdata = head(cd, 3), eps = 3e-4))
})

# ------------------------------------------------------- likelihood estimators
keep("probit", "stats", function(l)
  two(confint.default(glm(b ~ d + x1 + x2, binomial("probit"), d, control = tight), level = l)))
keep("cloglog", "stats", function(l)
  two(confint.default(glm(b ~ d + x1 + x2, binomial("cloglog"), d, control = tight), level = l)))
keep("ordinal_model", "ordinal", function(l) two(confint(
  ordinal::clm(factor(ord) ~ d + x1 + x2, data = cd, control = ordinal::clm.control(gradTol = 1e-12)),
  type = "Wald", level = l, parm = c("d", "x1", "x2"))))
keep("survreg", "survival", function(l) two(confint(survreg(
  Surv(dur, ev == 1) ~ d + x1 + x2, d, dist = "weibull",
  control = survreg.control(rel.tolerance = 1e-13, maxiter = 200)), level = l)))
keep("svyglm", "survey", function(l) {
  des <- survey::svydesign(ids = ~g, weights = ~w, data = cd)
  two(confint(survey::svyglm(y ~ d + x1, des), level = l, ddf = survey::degf(des)))
})
keep("svymean", "survey", function(l) {
  des <- survey::svydesign(ids = ~g, weights = ~w, data = cd)
  num(confint(survey::svymean(~y, des), level = l, df = survey::degf(des)))
})
keep("svytotal", "survey", function(l) {
  des <- survey::svydesign(ids = ~g, weights = ~w, data = cd)
  num(confint(survey::svytotal(~y, des), level = l, df = survey::degf(des)))
})
keep("gee", "geepack", function(l) {
  h <- cd[order(cd$g), ]
  b <- broom::tidy(geepack::geeglm(b ~ d + x1 + x2, binomial, h, id = g, corstr = "independence"),
                   conf.int = TRUE, conf.level = l)
  two(b[, c("conf.low", "conf.high")])
})

# --------------------------------------- inverted tests: weak instruments
wk <- ivmodel::ivmodel(Y = cd$y, D = cd$e1, Z = cd[c("z1", "z2")], X = cd[c("x1", "x2")])
keep("anderson_rubin_ci", "ivmodel", function(l) num(ivmodel::AR.test(wk, alpha = 1 - l)$ci))
keep("conditional_lr_ci", "ivmodel", function(l) {
  # CLR()$ci stops its search for the limits at about 1e-5; the limits here are
  # the null values at which ivmodel's own p-value is alpha
  gap <- function(b) ivmodel::CLR(wk, beta0 = b)$p.value - (1 - l)
  ci <- num(ivmodel::CLR(wk, alpha = 1 - l)$ci)
  tight <- sapply(ci, function(b) uniroot(gap, b + c(-1e-3, 1e-3), tol = 1e-13)$root)
  stopifnot(max(abs(tight - ci)) < 1e-4)
  list(limits = tight, printed = ci)
})
one <- ivmodel::ivmodel(Y = cd$y, D = cd$e1, Z = cd["z1"], X = cd[c("x1", "x2")])
keep("anderson_rubin_ci_one", "ivmodel", function(l) num(ivmodel::AR.test(one, alpha = 1 - l)$ci))

# -------------------------------------------- systems, robust, latent, spatial
keep("heckman", "sampleSelection", function(l) {
  m <- sampleSelection::selection(sel ~ z1 + x1, y ~ x1 + d, data = cd, method = "ml",
                                  tol = 1e-12, reltol = 1e-14, gradtol = 1e-10)
  # confint() looks the rows up by name, so the outcome equation's intercept
  # and x1 come back as those of the selection equation: rows 4 and 5 left out
  two(confint(m, level = l)[c(1:3, 6:8), ])
})
keep("path_analysis", "lavaan", function(l) {
  m <- lavaan::sem("e1 ~ a*z1 + x1\n y ~ b*e1 + z1 + x1\n ab := a*b", cd)
  p <- lavaan::parameterEstimates(m, level = l)
  two(p[p$op %in% c("~", ":="), c("ci.lower", "ci.upper")])
})
keep("robreg", "robustbase", function(l) {
  # the constants for a breakdown point of 0.5 and an efficiency of 0.95 to all
  # digits: the defaults of lmrob are 1.54764 and 4.685061, which moves the
  # scale and the standard errors by about 1e-6
  set.seed(1)
  m <- robustbase::lmrob(y ~ d + x1 + x2, cd, control = robustbase::lmrob.control(
    tuning.chi = 1.5476449809282264, tuning.psi = 4.685064948543196, rel.tol = 1e-13, refine.tol = 1e-13, max.it = 5000, k.max = 5000, nResample = 1000))
  two(confint(m, level = l))
})
keep("cox_frailty", "survival", function(l) {
  # sparse = FALSE: the exact Hessian; the default for more than five groups
  # sets the off-diagonal part of the frailty block to zero (SE 0.4% larger)
  m <- coxph(Surv(dur, ev == 1) ~ d + x1 + frailty(g, distribution = "gamma", theta = 0.3,
                                                   sparse = FALSE), cd,
             control = coxph.control(eps = 1e-12, iter.max = 100, outer.max = 100))
  two(confint(m, level = l)[1:2, ])
})
keep("cuminc", "survival", function(l) {
  h <- transform(d, e = factor(ev, 0:2)); h$id <- seq_len(nrow(h))
  at3 <- function(type) {
    s <- summary(survfit(Surv(dur, e) ~ 1, h, conf.int = l, conf.type = type), times = c(1, 2, 3))
    two(cbind(s$lower[, 2], s$upper[, 2]))
  }
  list(plain = at3("plain"), `log-log` = at3("log-log"))
})
# generalized ordered logit: every effect nominal; the observed information, as
# in sp.gologit (VGAM's cumulative() has the expected one). clm models
# P(Y <= j), so signs are turned and the two ends exchanged in the test
keep("gologit", "ordinal", function(l) two(confint(
  ordinal::clm(factor(ord) ~ 1, nominal = ~ d + x1 + x2, data = cd,
               control = ordinal::clm.control(gradTol = 1e-12, maxIter = 200)),
  type = "Wald", level = l)))
mset <- rep(1:90, 2); trt <- rep(1:0, each = 90)
yy <- c(cd$y[cd$d == 1][1:90], cd$y[cd$d == 0][1:90])
write.csv(data.frame(y = yy, treat = trt, set = mset), file.path(fx, "opt27_level_pairs.csv"), row.names = FALSE)
keep("rosenbaum_mstat", "sensitivitymult", function(l) {
  # senmCI() stops its search at about 1e-5; the limits here are the effects at
  # which the p-value of the package's own senm() is alpha / 2
  gap <- function(b, side) sensitivitymult::senm(yy, trt, mset, gamma = 1.2, tau = b,
                                                 alternative = side)$pval - (1 - l) / 2
  ci <- num(sensitivitymult::senmCI(yy, trt, mset, gamma = 1.2, alpha = 1 - l,
                                    twosided = TRUE)$ConfidenceInterval)
  tight <- mapply(function(b, side) uniroot(gap, b + c(-1e-3, 1e-3), side = side, tol = 1e-13)$root,
                  ci, c("greater", "less"))
  stopifnot(max(abs(tight - ci)) < 1e-4)
  list(limits = num(tight), printed = ci)
})

pd <- yy[trt == 1] - yy[trt == 0]
keep("rosenbaum_gamma", "DOS2", function(l) lapply(c(`1` = 1, `1.3` = 1.3), function(G) {
  # senWilcox() stops its search at about 1e-4; the p-value is a step function
  # of the effect, and the limit is the step at which its own p-value
  # crosses alpha / 2
  gap <- function(b, side) DOS2::senWilcox(pd - b, gamma = G, alternative = side)$pval - (1 - l) / 2
  ci <- num(DOS2::senWilcox(pd, gamma = G, conf.int = TRUE, alpha = 1 - l, alternative = "twosided")$ci)
  tight <- mapply(function(b, side) uniroot(gap, b + c(-1e-3, 1e-3), side = side, tol = 1e-13)$root,
                  ci, c("greater", "less"))
  stopifnot(max(abs(tight - ci)) < 2e-4)
  list(limits = num(tight), printed = ci)
}))

# ------------------------------------------------- event studies and thresholds
set.seed(7)
p <- expand.grid(t = 2001:2006, i = 1:130)
first <- sample(c(0, 2003, 2004, 2006), 130, TRUE, c(4, 2, 3, 2)); fe <- rnorm(130); xi <- rnorm(130)
p$first <- first[p$i]; p$x <- xi[p$i]
p$treated <- as.integer(p$first > 0 & p$t >= p$first)
p$y <- signif(fe[p$i] + 0.2 * (p$t - 2000) + 0.3 * p$x * (p$t - 2000) +
              p$treated * (0.5 + 0.2 * (p$t - p$first)) + rnorm(nrow(p)), 15)
p$x <- signif(p$x, 15); p$i <- 3 * p$i + 2
write.csv(p[c("i", "t", "first", "treated", "x", "y")], file.path(fx, "opt27_level_panel.csv"), row.names = FALSE)
p <- read.csv(file.path(fx, "opt27_level_panel.csv"))
keep("callaway_santanna", "did", function(l) {
  m <- did::att_gt("y", "t", "i", "first", xformla = ~x, data = p, bstrap = FALSE, cband = FALSE, alp = 1 - l)
  two(generics::tidy(did::aggte(m, type = "dynamic", bstrap = FALSE, cband = FALSE,
                                alp = 1 - l))[, c("event.time", "conf.low", "conf.high")])
})
keep("sun_abraham", "fixest", function(l) {
  m <- fixest::feols(y ~ sunab(ifelse(first == 0, 1e4, first), t) | i + t, p, vcov = ~i)
  r <- confint(m, level = l)
  cbind(e = as.numeric(sub("t::", "", rownames(r))), r) |> two()
})
keep("etwfe", "etwfe", function(l) {
  m <- etwfe::etwfe(y ~ 0, tvar = t, gvar = first, data = p, vcov = ~i, cgroup = "never")
  r <- as.data.frame(etwfe::emfx(m, type = "simple", conf_level = l, numderiv = "richardson"))
  num(r[1, c("conf.low", "conf.high")])
})
set.seed(11)
r1 <- data.frame(x = signif(runif(1500, -1, 1), 15), cut = rep(c(-0.3, 0.2, 0.5), c(500, 600, 400)))
r1$k <- rbinom(1500, 1, 0.45)
r1$y <- signif(with(r1, 1 + 0.6 * x - 0.4 * x^2 + (0.5 + 0.4 * k) * (x >= cut) + 0.3 * k + rnorm(1500, sd = 0.5)), 15)
write.csv(r1, file.path(fx, "opt27_level_rd.csv"), row.names = FALSE)
r1 <- read.csv(file.path(fx, "opt27_level_rd.csv"))
keep("rdmc", "rdmulti", function(l) {
  capture.output(m <- rdmulti::rdmc(r1$y, r1$x, r1$cut, level = 100 * l))
  two(t(m$CI))
})
keep("rdhte", "rdhte", function(l) {
  m <- rdhte::rdhte(r1$y, r1$x - r1$cut, covs.hte = factor(r1$k), h = 0.45, level = 100 * l)
  two(m$ci.rb)
})
cs <- transform(cd, lat = 30 + z1, lon = 100 + z2)
keep("conley", "conleyreg", function(l) {
  capture.output(m <- conleyreg::conleyreg(y ~ d + x1, cs, 60, lat = "lat", lon = "lon",
                                           kernel = "uniform"))
  two(confint(m, level = l))
})

# ------------------------- bias-aware limits, resampling, posteriors, partial id.
dd <- read.csv(file.path(fx, "rd_open_discrete.csv"))
keep("rd_discrete_bsd", "RDHonest", function(l) {
  r <- RDHonest::RDHonest(y ~ age, data = dd, cutoff = 18, M = 0.05, h = 5, alpha = 1 - l)$coefficients
  num(r[c("conf.low", "conf.high")])
})
keep("rd_discrete_bme", "RDHonest", function(l) {
  r <- RDHonest::RDHonestBME(y ~ age, data = dd, cutoff = 18, h = 4, order = 0, alpha = 1 - l)$coefficients
  num(r[c("conf.low", "conf.high")])
})
frd <- read.csv(file.path(fx, "rd_iv_frd.csv"))
keep("rd_bias_aware_fuzzy", "RDHonest", function(l) {
  r <- RDHonest::RDHonest(y | d ~ x, data = frd, M = c(1, 0.5), h = 0.5, alpha = 1 - l)$coefficients
  num(r[c("conf.low", "conf.high")])
})
cd$cl <- ((cd$g - 1) / 7) %% 10       # ten clusters: all 1,024 sign vectors
wb <- lm(y ~ d + x1 + x2, cd)
keep("wild_cluster_boot", "fwildclusterboot", function(l) {
  num(confint(fwildclusterboot::boottest(wb, clustid = "cl", param = "d", B = 9999,
                                         sign_level = 1 - l, tol = 1e-13, maxiter = 500)))
})
hd <- fromJSON(file.path(fx, "sensitivity_rr_inputs.json"), simplifyVector = FALSE)
hd <- hd[[setdiff(names(hd), "_provenance")[1]]]
keep("sensitivity_rr", "HonestDiD", function(l) {
  b <- as.numeric(unlist(hd$betahat)); S <- matrix(as.numeric(unlist(hd$sigma)), length(b), byrow = TRUE)
  r <- HonestDiD::createSensitivityResults_relativeMagnitudes(
    betahat = b, sigma = S, numPrePeriods = hd$npre, numPostPeriods = length(b) - hd$npre,
    Mbarvec = c(0, 0.5, 1), method = "Conditional", l_vec = matrix(as.numeric(unlist(hd$l_vec))), alpha = 1 - l)
  two(cbind(r$lb, r$ub))
})
# conjugate posteriors: equal-tailed quantiles of the closed form
keep("bayes_conjugate", "stats", function(l) {
  p <- c((1 - l) / 2, (1 + l) / 2)
  list(binomial = qbeta(p, 1 + 37, 1 + 83), poisson = qgamma(p, 2 + sum(ev), 0.5 + sum(pop) / 100))
})

# ------------------------------------------------------ the level of a test
keep("power", "pwr", function(l) list(
  two_proportions = power.prop.test(n = 140, p1 = 0.3, p2 = 0.45, sig.level = 1 - l, strict = TRUE)$power,
  case_control = power.prop.test(n = 140, p1 = 0.3, p2 = 0.6 / 1.3, sig.level = 1 - l, strict = TRUE)$power,
  rct = pwr::pwr.norm.test(d = 0.2, n = 300, sig.level = 1 - l)$power))

out$versions <- lapply(setNames(used, used), function(p) as.character(packageVersion(p)))
out$versions$R <- as.character(getRversion())
write_json(out, file.path(fx, "opt27_level_R.json"), digits = I(17), auto_unbox = TRUE, pretty = TRUE)
