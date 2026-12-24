# ---------------------------------------------------------------------------
# Reference for tests/reference_parity/test_sem_groups_parity.py
#
# lavaan models with several groups, equality constraints, sampling weights,
# clusters and missing values. Writes sem_groups.csv (the data, simulated
# here) and sem_groups_lavaan_R.json.
#
# Requires: lavaan (0.6-21), jsonlite.
# Run:      Rscript tests/reference_parity/_fixtures/_generate_sem_groups.R
#           (from the repository root)
# ---------------------------------------------------------------------------
suppressMessages({library(lavaan); library(jsonlite)})
here <- "tests/reference_parity/_fixtures"
set.seed(20261215)
n <- 900
g <- rep(1:3, c(350, 300, 250))
x <- round(rnorm(n) + 0.3 * g, 3)
f1 <- 0.4 * x + c(0, 0.3, -0.2)[g] + rnorm(n, sd = c(1, 1.2, 0.9)[g])
f2 <- c(0.5, 0.7, 0.5)[g] * f1 + 0.2 * x + rnorm(n, sd = 0.8)
ind <- function(f, a, l, s = 0.7) round(a + l * f + rnorm(n, sd = s), 3)
d <- data.frame(g = g, x = x,
  a1 = ind(f1, 1, 1.0), a2 = ind(f1, 2, 0.8), a3 = ind(f1, 0, 1.2),
  b1 = ind(f2, 1, 1.0), b2 = ind(f2, 0.5, 0.7), b3 = ind(f2, 3, 0.9))
d$y <- round(0.5 * d$a1 + c(0.2, 0.4, 0.2)[g] * x + rt(n, 6), 3)
d$w <- round(exp(rnorm(n, sd = 0.5)), 3)
d$psu <- rep(1:60, length.out = n)
d$y_mis <- ifelse(runif(n) < 0.15, NA, d$y)
d$a2_mis <- ifelse(runif(n) < 0.10, NA, d$a2)
write.csv(d, file.path(here, "sem_groups.csv"), row.names = FALSE, na = "")
d <- read.csv(file.path(here, "sem_groups.csv"))

cfa <- "f1 =~ a1 + a2 + a3\n f2 =~ b1 + b2 + b3"
full <- paste0(cfa, "\n f2 ~ f1 + x\n f1 ~ x")
path <- "a1 ~ x\n y ~ a1 + x"
run <- function(m, ..., keep = TRUE) {
  # nlminb, the default, stops up to 6e-6 short even at rel.tol = 1e-13;
  # BFGS down to rounding does not. It must reach at least nlminb's
  # likelihood and have a zero gradient (lavaan may call it unconverged).
  first <- sem(m, d, ..., optim.force.converged = TRUE)
  fit <- sem(m, d, ..., optim.method = "BFGS", optim.force.converged = TRUE,
             control = list(reltol = 1e-18, maxit = 10000L))
  dx <- lavInspect(fit, "optim")$dx
  stopifnot(length(dx) > 0, max(abs(dx)) < 1e-7,
            logLik(fit) >= logLik(first) - 1e-8)
  p <- parameterEstimates(fit, standardized = TRUE)
  cols <- intersect(c("lhs", "op", "rhs", "group", "est", "se", "std.all"), names(p))
  f <- fitMeasures(fit)
  want <- c("chisq", "df", "pvalue", "baseline.chisq", "baseline.df", "cfi",
            "tli", "rmsea", "rmsea.ci.lower", "rmsea.ci.upper", "srmr", "logl",
            "aic", "bic", "npar", "chisq.scaling.factor", "chisq.scaled")
  want <- intersect(want, names(f))
  list(params = p[, cols], fit = as.list(f[want]))
}
cases <- list(
  configural = run(cfa, group = "g"),
  metric = run(cfa, group = "g", group.equal = "loadings"),
  scalar = run(cfa, group = "g", group.equal = c("loadings", "intercepts")),
  strict = run(cfa, group = "g",
               group.equal = c("loadings", "intercepts", "residuals")),
  all_equal = run(cfa, group = "g", group.equal = c("loadings", "intercepts",
    "residuals", "means", "lv.variances", "lv.covariances")),
  metric_stdlv = run(cfa, group = "g", group.equal = "loadings", std.lv = TRUE),
  full_regressions = run(full, group = "g",
    group.equal = c("loadings", "intercepts", "regressions")),
  path_labels = run(
    "a1 ~ c(p1, p2, p3)*x\n y ~ b*a1 + c(q, q, q3)*x\n gap := p2 - p1\n ind := p1*b",
    group = "g"),
  path_oim = run(path, group = "g", information = "observed"),
  path_mlr = run(path, group = "g", estimator = "MLR"),
  cfa_mlr = run(cfa, estimator = "MLR"),
  cfa_weights = run(cfa, sampling.weights = "w"),
  path_weights = run(path, sampling.weights = "w"),
  scalar_weights = run(cfa, group = "g", sampling.weights = "w",
                       group.equal = c("loadings", "intercepts")),
  path_cluster = run(path, cluster = "psu"),
  cfa_fiml = run("f1 =~ a1 + a2_mis + a3\n f1 ~ x\n y_mis ~ f1", group = "g",
                 missing = "ml", group.equal = "loadings")
)
out <- list(r_version = R.version.string,
            lavaan_version = as.character(packageVersion("lavaan")),
            cases = cases)
write_json(out, file.path(here, "sem_groups_lavaan_R.json"), digits = NA,
           auto_unbox = TRUE, na = "null")
