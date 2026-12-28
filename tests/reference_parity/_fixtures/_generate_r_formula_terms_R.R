# What R makes of the expressions analysts write inside a formula: every
# coefficient and standard error, for the translations of sp.from_r and for the
# formulas of sp. Run from this directory:
#   Rscript _generate_r_formula_terms_R.R
suppressPackageStartupMessages({
  library(fixest); library(lfe); library(splines); library(MASS)
  library(AER); library(estimatr); library(sandwich)
library(MatchIt); library(car)
})
setFixest_notes(FALSE); setFixest_nthreads(1)
RNGkind("Mersenne-Twister", "Inversion", "Rejection")
tight <- glm.control(epsilon = 1e-14, maxit = 100)
d <- merge(read.csv("stata_more_commands_data.csv"), read.csv("r_calls_extra.csv"),
           by = "tt")
full <- c(
  'lm(yy ~ poly(x1, 2, raw = TRUE), d)',
  'lm(yy ~ poly(x1, 2), d)',
  'lm(yy ~ ns(x1, 3), d)',
  'lm(yy ~ bs(x1, df = 4), d)',
  'lm(yy ~ x1 + offset(x2), d)',
  'lm(yy ~ x1 + I(g %in% c(1, 2)), d)',
  'lm(yy ~ relevel(factor(g), ref = "2"), d)',
  'lm(yy ~ x1 + C(factor(g), contr.sum), d)',
  'lm(yy ~ x1/x2, d)',
  'lm(yy ~ factor(g)/x1, d)',
  'lm(yy ~ (x1 + x2 + frac)^2, d)',
  'lm(yy ~ x1^2, d)',
  'lm(yy ~ I(x1^2) + I(x1 > 0), d)',
  'lm(yy ~ ifelse(x1 > 0, 1, 0), d)',
  'lm(yy ~ exp(x1) + sqrt(t) + abs(x2), d)',
  'lm(scale(yy) ~ scale(x1), d)',
  'lm(yy ~ cut(x1, c(-10, 0, 1, 10)), d)',
  'lm(yy ~ cut(x1, 3), d)',
  'lm(yy ~ as.numeric(x1 > 0.5), d)',
  'lm(yy ~ x1 * factor(g), d)',
  'lm(yy ~ x1:factor(g), d)',
  'lm(yy ~ factor(g):factor(bb), d)',
  'lm(yy ~ factor(g) - 1, d)',
  'lm(yy ~ 0 + factor(g) + x1, d)',
  'lm(yy ~ x1 + x2 - x1, d)',
  'lm(yy ~ x1 * x2 - x1:x2, d)',
  'lm(yy ~ pmax(x1, 0) + pmin(x1, 0), d)',
  'lm(yy ~ x1 + (x2 > 1), d)',
  'lm(yy ~ round(x1, 1), d)',
  'lm(yy ~ interaction(g, bb), d)',
  'lm(yy ~ sin(x1) + cos(x2), d)',
  'lm(yy ~ x1 + 1, d)',
  'lm(yy ~ +x1, d)',
  'lm(yy ~ I(x1/x2), d)',
  'lm(yy ~ I(x1*x2) + I(-x1), d)',
  'lm(I(yy*100) ~ x1, d)',
  'lm(yy ~ I((x1 - mean(x1))^2), d)',
  'lm(yy ~ I(x1 == 1 | g == 2), d)',
  'lm(yy ~ I(g == 1 & x1 > 0), d)',
  'lm(yy ~ I(!bb), d)',
  'lm(yy ~ I(tt %% 3) + I(tt %/% 50), d)',
  'lm(yy ~ as.integer(x1) + as.factor(g), d)',
  'lm(yy ~ x1, d, subset = g == 1)',
  'glm(cc ~ x1 + offset(log(t)), family = poisson, data = d, control = tight)',
  'glm(cc ~ x1, family = poisson, data = d, offset = log(t), control = tight)',
  'glm(cbind(s10, 10 - s10) ~ x1, family = binomial, data = d, control = tight)',
  'feols(yy ~ x1 | grp, d)',
  'feols(yy ~ x1 + x2 | g^sup, d, vcov = "iid")',
  'feols(yy ~ i(ti, bb, ref = 5) | grp + ti, d, cluster = ~grp)',
  'feols(yy ~ i(ti, bb, 5) | grp + ti, d, cluster = ~grp)',
  'feols(yy ~ x1 | grp[ti], d, vcov = "iid")',
  'feols(yy ~ x1 | grp[[ti]], d, vcov = "iid")',
  'feols(yy ~ l(x1, 1:2) | grp, d, panel.id = ~grp + ti)',
  'feols(yy ~ x1 | grp, d, vcov = "twoway")',
  'feols(yy ~ x1 | grp, d, vcov = NW(2) ~ grp + ti)',
  'feols(yy ~ x1 | grp, d, se = "hetero")',
  'feols(yy ~ x1 | grp, d, se = "cluster")',
  'feols(yy ~ x1 | grp, d, cluster = c("grp", "ti"))',
  'feols(yy ~ x1 | grp, d, cluster = ~grp + ti)',
  'feols(yy ~ x1 | grp, d, ~g^sup)',
  'feols(yy ~ x1 | grp, d, weights = d$t)',
  'feols(yy ~ x1 | grp, d, ssc = ssc(adj = FALSE))',
  'feols(yy ~ x1 | grp, d, vcov = "HC1")',
  'feols(yy ~ x1, d, vcov = "HC3")',
  'feols(yy ~ x1^2 | grp, d)',
  'feols(yy ~ x1 %in% c(1, 2), d)',
  'feols(yy ~ (x1 + x2)^2, d)',
  'feols(yy ~ factor(g) + x1, d)',
  'feols(yy ~ i(g), d)',
  'feols(yy ~ i(g, ref = 2), d)',
  'feols(yy ~ i(g, x1), d)',
  'feols(yy ~ i(g, i.bb), d)',
  'feols(yy ~ x1 - 1, d)',
  'feols(yy ~ x1 | 0, d)',
  'feols(yy ~ poly(x1, 2) | grp, d)',
  'feols(log(t) ~ x1 | grp, d)',
  'feols(yy ~ x1 | grp | x2 ~ frac, d)',
  'felm(yy ~ x1 | grp + ti, d)',
  'felm(yy ~ x1 | grp | 0 | grp, d)',
  'felm(yy ~ x1 | grp | 0 | grp + ti, d)',
  'felm(yy ~ x2 | grp | (x1 ~ frac) | grp, d)',
  'feols(yy ~ bs(x1, df = 4), d, vcov="iid")',
  'feols(yy ~ x1 | grp, d, vcov = "HC3")',
  'feols(yy ~ x1 | grp + ti, d, vcov = "twoway")',
  'feols(yy ~ x1 | grp + ti, d, se = "twoway")',
  'feols(yy ~ x1 | grp + ti, d, vcov = "cluster")',
  'feols(yy ~ x1, d, vcov = "HC2")',
  'feols(yy ~ x1 | grp, d, vcov = DK(2) ~ ti)',
  'feols(yy ~ x1 | grp, d, vcov = "NW", panel.id = ~grp + ti)',
  'feols(yy ~ x1 | grp, d, vcov = NW(1), panel.id = ~grp + ti)',
  'feols(yy ~ x1 + offset(x2) | grp, d)',
  'feols(yy ~ x1 | grp, d, offset = ~x2)',
  'feols(yy ~ x1, d, vcov = "HC2", weights=~t)',
  'feols(yy ~ x1, d, vcov = "HC3", weights=~t)',
  'feglm(bb ~ x1, d, family="logit", vcov = "HC3")',
  'glm.nb(cnt ~ x1 + offset(log(t)), data = d)',
  'lm(yy ~ x1 + offset(log(t)) + x2, d)',
  'lm(log(t) ~ x1 + offset(x2), d)',
  'glm(bb ~ x1 + offset(x2), family = binomial, data = d, control = tight)',
  'feols(yy ~ x1 | grp + ti, d, vcov = "twoway", ssc = ssc(cluster.df = "conventional"))',
  'feols(yy ~ x1 | grp, d, cluster = ~grp, ssc = ssc(fixef.K = "full"))',
  'feols(yy ~ x1 + scale(x2) | grp, d)',
  'lm(yy ~ scale(x1) + scale(x2), d)',
  'lm(yy ~ I(scale(x1)), d)',
  'lm(yy ~ sqrt(abs(x1)) + I(x1 >= mean(x1)), d)',
  'lm(yy ~ log(t, base = 10), d)',
  'lm(yy ~ factor(g == 1), d)',
  'lm(yy ~ as.factor(ifelse(g == 1, 1, 0)), d)',
  'feols(yy ~ i(ti, bb, ref = c(5, 6)) | grp + ti, d, cluster = ~grp)',
  'ivreg(yy ~ x1 + I(g %in% c(1,2)) | I(g %in% c(1,2)) + frac, data = d)',
  'ivreg(yy ~ x1 + x2 | frac + x2, data = d)',
  'lm_robust(yy ~ x1 + ifelse(g == 1, 1, 0), d, se_type = "HC1")'
)
# missing values in the outcome, a number and a factor, on different rows
set.seed(3)
n <- 120
m <- data.frame(x = round(rnorm(n), 2), z = rnorm(n), g = sample(1:3, n, TRUE))
m$y <- m$x + m$z + rnorm(n)
m$x[c(3, 9, 40)] <- NA; m$g[c(5, 9, 77)] <- NA; m$y[c(1, 2, 50, 51)] <- NA
write.csv(format(m, digits = 17, trim = TRUE), "r_formula_terms_missing.csv",
          row.names = FALSE, quote = FALSE)
m <- read.csv("r_formula_terms_missing.csv")
terms <- c(
  'y ~ I(x > 0)',
  'y ~ (x > 0) + z',
  'y ~ I(x > 0 & g == 1)',
  'y ~ I(x > 0 | g == 1)',
  'y ~ I(!(x > 0))',
  'y ~ I(x %in% c(0.1,-0.2,0.3)) + z',
  'y ~ ifelse(x > 0, z, -z)',
  'y ~ as.numeric(x > 0)',
  'y ~ I((z - mean(z))^2)',
  'y ~ scale(z)',
  'y ~ scale(x)',
  'y ~ poly(z,2)',
  'y ~ cut(z, c(-9,0,1,9))',
  'y ~ cut(z, c(-1,0,1))',
  'y ~ relevel(factor(g), ref="3")',
  'y ~ C(factor(g), contr.helmert)',
  'y ~ C(factor(g), contr.poly)',
  'y ~ C(factor(g), contr.sum)',
  'y ~ pmax(x, 0)',
  'y ~ is.na(x) + z',
  'y ~ I(is.na(x)) + z',
  'y ~ round(z)',
  'y ~ ns(z,3)',
  'y ~ x + I(z>median(z))',
  'y ~ cut(z, c(-1,0,1), include.lowest=TRUE, right=FALSE)',
  'y~as.integer(z)',
  'y ~ log(z + 10, 2)',
  'y ~ I(z %/% 1) + I(z %% 1)',
  'y ~ I(x != 0.1)',
  'y ~ I((z-mean(z))/sd(z))',
  'y ~ x^2 + z',
  'y ~ poly(z, 2) + factor(g)',
  'y ~ scale(z) + factor(g) + I(x > 0)',
  'y ~ I(x > 0) + I(z - mean(z)) + factor(g)'
)
gaps <- c(paste0("lm(", terms, ", data = m)"),
          paste0('feols(', terms, ', data = m, vcov = "iid")'))
rows <- function(set, calls) {
  out <- lapply(calls, function(call) {
    fit <- tryCatch(suppressWarnings(suppressMessages(eval(parse(text = call)))),
                    error = function(e) NULL)
    if (is.null(fit)) { message("R cannot fit ", call); return(NULL) }
    s <- if (inherits(fit, "fixest")) coeftable(fit) else coef(summary(fit))
    s <- s[!is.na(s[, 1]), , drop = FALSE]
    data.frame(set = set, call = call, term = rownames(s),
               b = formatC(s[, 1], digits = 17, format = "g"),
               se = formatC(s[, 2], digits = 17, format = "g"))
  })
  do.call(rbind, out)
}
# HC2 / HC3 of a weighted fit and of a GLM, from sandwich
hc <- function(call, type) {
  fit <- eval(parse(text = call))
  data.frame(set = "sandwich", call = paste(type, call), term = names(coef(fit)),
             b = formatC(coef(fit), digits = 17, format = "g"),
             se = formatC(sqrt(diag(vcovHC(fit, type))), digits = 17, format = "g"))
}
fits <- c("lm(yy ~ x1 + x2, d)", "lm(yy ~ x1 + x2, d, weights = t)",
          "glm(cc ~ x1, poisson, d, control = tight)",
          "glm(bb ~ x1, binomial, d, control = tight)")
sand <- do.call(rbind, lapply(fits, function(f) rbind(hc(f, "HC2"), hc(f, "HC3"))))
# F and p of each row of an analysis of variance; Fisher's exact test
tables <- c(
  "summary(aov(yy ~ factor(g) + x1, data = d))",
  "aov(yy ~ x1 + factor(g) * factor(bb), d)",
  "anova(lm(yy ~ factor(g) * x1, data = d))",
  "anova(lm(yy ~ factor(g) * x1 + x2 + I(x2^2), data = d))",
  "aov(yy ~ x1:x2 + factor(g) * factor(bb) + x1 + x2, d)",
  "Anova(lm(yy ~ factor(g) * x1 + x2, data = d))",
  'Anova(lm(yy ~ factor(g) * x1 + x2, data = d), type = "III")')
old <- options(contrasts = c("contr.sum", "contr.poly"))
fs <- do.call(rbind, lapply(tables, function(call) {
  a <- eval(parse(text = call))
  if (inherits(a, "aov")) a <- summary(a)
  if (inherits(a, "summary.aov")) a <- a[[1]]
  a <- as.data.frame(a)
  a <- a[!is.na(a[["F value"]]) & rownames(a) != "(Intercept)", ]
  data.frame(set = "table", call = call, term = trimws(rownames(a)),
             b = formatC(a[["F value"]], digits = 17, format = "g"),
             se = formatC(a[["Pr(>F)"]], digits = 17, format = "g"))
}))
options(old)
exact <- do.call(rbind, lapply(c(
  "fisher.test(table(d$event, d$bb))",
  "fisher.test(d$bb, d$event, conf.level = 0.9)"), function(call) {
  f <- eval(parse(text = call))
  data.frame(set = "fisher", call = call, term = c("p", "lower", "upper"),
             b = formatC(c(f$p.value, f$conf.int), digits = 17, format = "g"),
             se = "0")
}))
# the difference in means of yy in the matched sample
matched <- do.call(rbind, lapply(c(
  "matchit(bb ~ x1 * as.factor(g) + log(x2^2) + I(x2 > 0), data = d)",
  "matchit(!bb ~ x1 + sqrt(abs(x2)), data = d)"), function(call) {
  m <- suppressWarnings(eval(parse(text = call)))
  kept <- m$weights > 0
  treated <- as.logical(m$treat)
  data.frame(set = "matched", call = call, term = "difference",
             b = formatC(mean(d$yy[kept & treated]) - mean(d$yy[kept & !treated]),
                         digits = 17, format = "g"), se = "0")
}))
write.table(rbind(rows("full", full), rows("gaps", gaps), sand, fs, exact, matched),
            "r_formula_terms_R.csv", sep = "\t", row.names = FALSE, qmethod = "double")
