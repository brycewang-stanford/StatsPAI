# R references of the 2026-12-20 regression parity round.
#
#   Rscript tests/reference_parity/_fixtures/_generate_pc_regression_R.R
#
# (run from the repository root). Reads the pc_regression_*.csv files written
# by _generate_pc_regression_data.py and writes pc_regression_R.json with 17
# significant digits. Packages: copula, MASS, e1071, AER, performance, car,
# jsonlite (versions are recorded in the fixture).

suppressPackageStartupMessages({
  library(jsonlite)
  library(MASS)
})
fix <- "tests/reference_parity/_fixtures"
rd <- function(name) read.csv(file.path(fix, paste0("pc_regression_", name, ".csv")))
out <- list()
out$versions <- list(
  R = R.version.string,
  copula = as.character(packageVersion("copula")),
  MASS = as.character(packageVersion("MASS")),
  e1071 = as.character(packageVersion("e1071")),
  AER = as.character(packageVersion("AER")),
  performance = as.character(packageVersion("performance")),
  car = as.character(packageVersion("car"))
)

# ------------------------------------------------------------------ pobs
d <- rd("pobs")
out$pobs <- list()
for (ties in c("average", "max", "min", "first")) {
  out$pobs[[ties]] <- unname(as.matrix(copula::pobs(as.matrix(d), ties.method = ties)))
}

# ---------------------------------------------------------------- hclust
d <- rd("cluster")
dist_of <- function(metric) {
  if (metric == "sqeuclidean") dist(d)^2 else dist(d, method = metric)
}
cases <- list(
  c("complete", "euclidean"), c("single", "euclidean"), c("average", "euclidean"),
  c("mcquitty", "euclidean"), c("ward.D2", "euclidean"), c("ward.D", "sqeuclidean"),
  c("centroid", "sqeuclidean"), c("median", "sqeuclidean"),
  c("average", "manhattan"), c("complete", "maximum"), c("single", "manhattan"),
  c("ward.D2", "maximum")
)
out$hclust <- list()
for (cs in cases) {
  h <- hclust(dist_of(cs[2]), method = cs[1])
  out$hclust[[paste(cs[1], cs[2], sep = "|")]] <- list(
    height = h$height, merge = unname(h$merge), order = h$order,
    cut4 = unname(cutree(h, k = 4)), cut7 = unname(cutree(h, k = 7)),
    # centroid and median trees have inversions: cutree(h = ) refuses them
    cut_h = tryCatch(unname(cutree(h, h = median(h$height))), error = function(e) NULL),
    h = median(h$height)
  )
}

# ---------------------------------------------------------------- kmeans
km <- function(rows) {
  k <- kmeans(d, centers = d[rows, ], algorithm = "Lloyd", iter.max = 100)
  list(
    rows = rows, cluster = unname(k$cluster), centers = unname(as.matrix(k$centers)),
    withinss = k$withinss, tot_withinss = k$tot.withinss, betweenss = k$betweenss,
    totss = k$totss, size = k$size, iter = k$iter
  )
}
out$kmeans <- list(first3 = km(1:3), given4 = km(c(5, 9, 20, 33)), last5 = km(36:40))

# --------------------------------------------------------------- discrim
d <- rd("discrim")
d$g <- factor(d$g)
l <- lda(g ~ x1 + x2 + x3, d)
leq <- lda(g ~ x1 + x2 + x3, d, prior = c(1, 1, 1) / 3)
q <- qda(g ~ x1 + x2 + x3, d)
qeq <- qda(g ~ x1 + x2 + x3, d, prior = c(1, 1, 1) / 3)
nb <- e1071::naiveBayes(g ~ x1 + x2 + x3, d)
out$discrim <- list(
  lda_posterior = unname(predict(l)$posterior),
  lda_class = as.integer(as.character(predict(l)$class)),
  lda_equal_posterior = unname(predict(leq)$posterior),
  lda_cv_posterior = unname(lda(g ~ x1 + x2 + x3, d, CV = TRUE)$posterior),
  lda_svd = l$svd,
  qda_posterior = unname(predict(q)$posterior),
  qda_equal_posterior = unname(predict(qeq)$posterior),
  qda_cv_posterior = unname(qda(g ~ x1 + x2 + x3, d, CV = TRUE)$posterior),
  nb_posterior = unname(predict(nb, d, type = "raw")),
  nb_mean = sapply(nb$tables, function(t) t[, 1]),
  nb_sd = sapply(nb$tables, function(t) t[, 2])
)

# -------------------------------------------------------- dispersiontest
d <- rd("counts")
m <- glm(y ~ x1 + x2, data = d, family = poisson,
         control = glm.control(epsilon = 1e-14, maxit = 100))
out$dispersiontest <- list()
for (tr in list(NULL, 1, 2)) {
  for (alt in c("greater", "two.sided", "less")) {
    t <- AER::dispersiontest(m, trafo = tr, alternative = alt)
    key <- paste(if (is.null(tr)) "none" else tr, alt, sep = "|")
    out$dispersiontest[[key]] <- list(
      statistic = unname(t$statistic), pvalue = t$p.value,
      estimate = unname(t$estimate), estimate_name = names(t$estimate)
    )
  }
}

# --------------------------------------------------- check_zeroinflation
d <- rd("zi")
m <- glm(y ~ x, data = d, family = poisson,
         control = glm.control(epsilon = 1e-14, maxit = 100))
z <- performance::check_zeroinflation(m)
nb2 <- MASS::glm.nb(y ~ x, data = d, control = glm.control(epsilon = 1e-14, maxit = 200))
out$check_zeroinflation <- list(
  poisson = list(
    predicted = z$predicted.zeros, observed = z$observed.zeros, ratio = z$ratio,
    tolerance = z$tolerance, predicted_exact = sum(dpois(0, fitted(m)))
  ),
  # performance simulates the negative binomial zeros (random); the exact
  # expected count is the closed form below
  nb2 = list(
    theta = nb2$theta, observed = sum(d$y == 0),
    predicted_exact = sum(dnbinom(0, size = nb2$theta, mu = fitted(nb2)))
  )
)

# ----------------------------------------------------------------- anova
d <- rd("anova")
d$treat <- factor(d$treat)
d$dep <- factor(d$dep)
tab <- function(a) {
  a <- as.data.frame(a)
  lapply(split(a, rownames(a)), function(r) as.list(r))
}
sum_contr <- list(treat = contr.sum, dep = contr.sum)
m1 <- lm(y ~ treat * dep + x, d)
m3 <- lm(y ~ treat * dep + x, d, contrasts = sum_contr)
m0 <- lm(y ~ treat * dep, d, contrasts = sum_contr)
out$anova <- list(
  type1 = tab(anova(m1)),
  type2 = tab(car::Anova(m1, type = 2)),
  type3 = tab(car::Anova(m3, type = 3)),
  type3_factorial = tab(car::Anova(m0, type = 3)),
  type2_factorial = tab(car::Anova(lm(y ~ treat * dep, d), type = 2))
)

# ------------------------------------------------------- factor and pca
d <- rd("factor")
# the default optim() tolerance leaves the loadings 2e-6 short of the maximum
fa <- factanal(d, 2, rotation = "none",
               control = list(opt = list(factr = 1, pgtol = 0, maxit = 10000)))
fa_default <- factanal(d, 2, rotation = "none")
pc <- prcomp(d, scale. = TRUE)
pv <- prcomp(d)
out$factanal <- list(
  loadings = unname(unclass(fa$loadings)), uniquenesses = unname(fa$uniquenesses),
  statistic = unname(fa$STATISTIC), dof = unname(fa$dof), pval = unname(fa$PVAL),
  objective = fa$criteria[["objective"]], n = fa$n.obs,
  default_uniquenesses = unname(fa_default$uniquenesses)
)
out$prcomp <- list(
  correlation = list(eigenvalues = pc$sdev^2, rotation = unname(pc$rotation),
                     scores_head = unname(pc$x[1:5, ])),
  covariance = list(eigenvalues = pv$sdev^2, rotation = unname(pv$rotation),
                    scores_head = unname(pv$x[1:5, ]))
)

# -------------------------------------------------------------- invlogit
d <- rd("invlogit")
out$invlogit <- list(x = d$x, plogis = plogis(d$x))

# ----------------------------------------------------------------- snaft
# Hernan & Robins, "Causal Inference: What If", Program 17.5: the
# estimating function of the structural nested AFT model with artificial
# censoring at K = 120 months, evaluated on the 318 deaths.
d <- rd("snaft")
sumeef <- function(psi) {
  K <- 120
  if (psi >= 0) {
    delta <- ifelse(d$qsmk == 0 | (d$qsmk == 1 & psi <= log(K / d$survtime)), 1, 0)
  } else {
    delta <- ifelse(d$qsmk == 1 | (d$qsmk == 0 & psi > log(d$survtime / K)), 1, 0)
  }
  smat <- delta * (d$qsmk - d$p_qsmk)
  sval <- sum(smat)
  smat <- smat - sval / nrow(d)
  sigma <- sum(smat * smat)
  if (sigma == 0) sigma <- 1e-16
  sval * sval / sigma
}
grid <- c(-0.3, -0.2232, -0.2231, -0.2, -0.1, -0.06, -0.05, -0.045, -0.04, 0,
          0.05, 0.1, 0.2, 0.3331, 0.3332, 0.4)
fine <- seq(-0.4, 0.5, by = 1e-4)
vals <- sapply(fine, sumeef)
inside <- fine[vals < qchisq(0.95, 1)]
opt <- optimize(sumeef, interval = c(-0.2, 0.2))
out$snaft <- list(
  n = nrow(d), grid = grid, statistic = sapply(grid, sumeef),
  optimize_psi = opt$minimum, optimize_objective = opt$objective,
  fine_step = 1e-4, fine_min = min(vals),
  fine_argmin_lo = min(fine[vals == min(vals)]),
  fine_argmin_hi = max(fine[vals == min(vals)]),
  fine_ci_lo = min(inside), fine_ci_hi = max(inside), crit = qchisq(0.95, 1)
)

writeLines(
  toJSON(out, digits = 17, auto_unbox = TRUE, pretty = TRUE, null = "null"),
  file.path(fix, "pc_regression_R.json")
)
cat("wrote pc_regression_R.json\n")
