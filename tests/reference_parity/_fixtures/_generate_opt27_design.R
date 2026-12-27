# Reference numbers of test_opt27_design_R_parity.py.
#
# * declare: estimand at every stage (mean of Y1 - Y0) and estimatr::lm_robust
#   (HC2) on the measured data. DeclareDesign computes its estimates with
#   lm_robust and its inquiries as such means.
# * cupac: out-of-fold predictions of lm(), pooled slope of y on them,
#   estimatr::difference_in_means of the adjusted outcome, with and without
#   clusters (composed: no R function runs all the steps).
# * diagnosands: base R on the simulations of DeclareDesign in
#   design_diagnosis_sims.csv.
# * power: pwr::pwr.norm.test with n - k - 1 observations.
# * alias: FrF2::FrF2(alias.info = 2 or 3), defaults of the catalogue.
# * gwlp: DoE.base::GWLP on some columns of the L18.
# * factorial: lm() with sum-to-zero codes, terms up to an order; summary().
# * augment: MaxPro::MaxProAugment on the design mapped to the unit cube.
#
#   Rscript tests/reference_parity/_fixtures/_generate_opt27_design.R
suppressMessages({
  library(estimatr); library(FrF2); library(DoE.base); library(MaxPro)
  library(pwr); library(jsonlite)
})
here <- "tests/reference_parity/_fixtures"
rd <- function(f) read.csv(file.path(here, f))
tab <- function(m) {
  t <- summary(m)$coefficients
  list(term = I(rownames(t)), estimate = I(unname(t[, 1])), se = I(unname(t[, 2])),
       p = I(unname(t[, 4])), low = I(unname(t[, 5])), high = I(unname(t[, 6])))
}

P <- rd("opt27_design_population.csv")
P$Y <- ifelse(P$Z == 1, P$Y1, P$Y0)
S <- P[P$sampled == 1, ]; M <- S[S$answered == 1, ]
declare <- list(
  population = mean(P$Y1 - P$Y0), sample = mean(S$Y1 - S$Y0),
  assigned = mean((S$Y1 - S$Y0)[S$Z == 1]), measured = mean(M$Y1 - M$Y0),
  measured_treated = mean((M$Y1 - M$Y0)[M$Z == 1]),
  fit = tab(lm_robust(Y ~ x + Z, data = M, se_type = "HC2")))

A <- rd("opt27_design_ab.csv")
A <- A[A$fold >= 0, ]
A$pred <- NA
for (k in 0:3) {
  m <- lm(y ~ x1 + x2, data = A[A$fold != k, ])
  A$pred[A$fold == k] <- predict(m, A[A$fold == k, ])
}
theta <- unname(coef(lm(y ~ pred, data = A))["pred"])
A$adj <- A$y - theta * (A$pred - mean(A$pred))
dim_ <- function(f) list(estimate = unname(f$coefficients), se = unname(f$std.error),
                         p = unname(f$p.value), low = unname(f$conf.low),
                         high = unname(f$conf.high))
cupac <- list(theta = theta,
              plain = dim_(difference_in_means(adj ~ d, data = A)),
              cluster = dim_(difference_in_means(adj ~ d, data = A, clusters = g)))

D <- rd("design_diagnosis_sims.csv")
D <- D[!is.na(D$estimate), ]
diagnosands <- lapply(split(D, paste(D$design, D$estimator, sep = "|")), function(s) list(
  mae = mean(abs(s$estimate - s$estimand)),
  q90 = unname(quantile(s$estimate, 0.9)), median_se = median(s$std.error)))

power <- lapply(list(c(80, 0.3, 0, 0, 1), c(60, 0.5, 3, 0.4, 2), c(25, -0.6, 2, 0.2, 1)),
  function(a) list(n = a[1], effect = a[2], k = a[3], r2 = a[4], sigma = a[5],
    power = pwr.norm.test(d = a[2] / (a[5] * sqrt(1 - a[4])), n = a[1] - a[3] - 1,
                          sig.level = 0.05)$power))

alias <- list()
for (a in list(c(16, 6, 3), c(16, 6, 2), c(8, 5, 2), c(16, 7, 3), c(32, 7, 3))) {
  i <- design.info(FrF2(a[1], a[2], alias.info = a[3], randomize = FALSE))
  al <- i$aliased
  alias[[length(alias) + 1]] <- list(runs = a[1], k = a[2], order = a[3],
    sets = I(unlist(al[setdiff(names(al), "legend")], use.names = FALSE)))
}

L <- as.data.frame(lapply(oa.design(L18), function(v) as.integer(as.character(v))))
L <- L[do.call(order, L), ]
gw <- lapply(list(c(1, 2, 4), c(2, 3, 5, 8)), function(j) list(
  columns = I(j - 1), pattern = I(as.numeric(GWLP(L[, j])))))

W <- rd("opt27_design_factorial.csv")
code <- function(v) ifelse(v == sort(unique(v))[2], 1, -1)
W4 <- data.frame(y = W$y, temp = code(W$temp), time = code(W$time), p = code(W$p),
                 op = code(W$op))
fac <- list()
for (o in 1:3) {
  s <- summary(lm(as.formula(paste0("y ~ (temp + time + p + op)",
                                           if (o > 1) paste0("^", o))), W4))$coefficients
  fac[[o]] <- list(order = o, term = I(rownames(s)), coef = I(unname(s[, 1])),
                   se = I(unname(s[, 2])), t = I(unname(s[, 3])), p = I(unname(s[, 4])))
}
s <- summary(lm(y ~ temp * p, W4))$coefficients
two <- list(term = I(rownames(s)), coef = I(unname(s[, 1])), se = I(unname(s[, 2])),
            t = I(unname(s[, 3])), p = I(unname(s[, 4])))

set.seed(3)
E0 <- matrix(runif(24), 8); C0 <- matrix(runif(900), 300)
aug <- MaxProAugment(E0, C0, 5)$Design
low <- c(-2, 100, 0); high <- c(3, 900, 0.01)
un <- function(U) t(low + t(U) * (high - low))
augment <- list(design = un(E0), candidates = un(C0), low = low, high = high,
                new = un(aug[9:13, ]))

write_json(list(
  versions = list(R = R.version.string, estimatr = as.character(packageVersion("estimatr")),
                  FrF2 = as.character(packageVersion("FrF2")),
                  DoE.base = as.character(packageVersion("DoE.base")),
                  MaxPro = as.character(packageVersion("MaxPro"))),
  declare = declare, cupac = cupac, diagnosands = diagnosands, power = power,
  alias = alias, l18 = unname(as.matrix(L)), gwlp = gw, factorial = fac,
  factorial_two = two, augment = augment),
  file.path(here, "opt27_design_R.json"), digits = NA, auto_unbox = TRUE)
