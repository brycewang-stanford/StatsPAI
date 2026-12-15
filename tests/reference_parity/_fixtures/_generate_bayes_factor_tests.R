# Reference values for tests/reference_parity/test_bayes_factor_tests_parity.py
# Run inside this folder: Rscript _generate_bayes_factor_tests.R
suppressMessages({library(BayesFactor); library(jsonlite)})
data(puzzles); set.seed(20261214)
lb <- function(b) {
  e <- extractBF(b, logbf = TRUE)
  data.frame(model = rownames(e), log_bf = e$bf, error = e$error)
}
d <- sleep$extra[1:10]; g <- sleep$extra[11:20]
out <- list()
out$versions <- list(R = R.version.string,
                     BayesFactor = as.character(packageVersion("BayesFactor")))
out$sleep <- list(x = d, y = g)
out$ttest <- list(
  paired = lb(ttestBF(d, g, paired = TRUE)),
  paired_wide = lb(ttestBF(d, g, paired = TRUE, rscale = "wide")),
  paired_less = lb(ttestBF(d, g, paired = TRUE, nullInterval = c(-Inf, 0))),
  two_sample = lb(ttestBF(d, g)),
  two_sample_interval = lb(ttestBF(d, g, rscale = 1, nullInterval = c(-.2, .5))),
  one_sample_mu = lb(ttestBF(g, mu = 1)))
out$correlation <- list(
  medium = lb(correlationBF(d, g)),
  ultrawide = lb(correlationBF(d, g, rscale = "ultrawide")),
  wide_attitude = lb(correlationBF(attitude$rating, attitude$critical,
                                   rscale = "wide")))
tabs <- list(a = matrix(c(30, 10, 18, 22), 2, byrow = TRUE),
             b = matrix(c(12, 5, 7, 3, 9, 14), 2, byrow = TRUE))
out$tables <- tabs
con <- list()
for (nm in names(tabs)) for (a in c(1, 2)) {
  f <- function(s, m = "rows")
    lb(contingencyTableBF(tabs[[nm]], s, m, priorConcentration = a))$log_bf
  con[[length(con) + 1]] <- list(
    table = nm, a = a, poisson = f("poisson"), joint = f("jointMulti"),
    rows = f("indepMulti"), columns = f("indepMulti", "cols"),
    hypergeometric = if (nm == "a") f("hypergeom") else NA)
}
out$contingency <- con
TG <- ToothGrowth; TG$dose_f <- factor(TG$dose)
# the default importance sampler of the package is off by about 0.006 here
# (checked with two-dimensional quadrature); plain Monte Carlo is not
it <- 1000000
out$tooth <- TG[, c("len", "supp", "dose")]
out$puzzles <- transform(puzzles, ID = as.integer(ID))
out$attitude <- attitude[, c("rating", "complaints", "privileges", "learning",
                             "critical")]
out$anova <- list(
  tooth = lb(anovaBF(len ~ supp * dose_f, TG, iterations = it, progress = FALSE,
                  method = "simple")),
  tooth_covariate = lb(lmBF(len ~ supp + dose, TG, iterations = it, method = "simple",
                            progress = FALSE)),
  puzzles = lb(anovaBF(RT ~ shape * color + ID, puzzles, whichRandom = "ID",
                       iterations = it, progress = FALSE,
                  method = "simple")),
  puzzles_id = lb(lmBF(RT ~ ID, puzzles, whichRandom = "ID")),
  puzzles_slope = lb(lmBF(RT ~ shape + color + shape:ID + ID, puzzles,
                          whichRandom = "ID", iterations = it, progress = FALSE,
                  method = "simple")))
out$regression <- lb(regressionBF(rating ~ complaints + privileges + learning,
                                  attitude, progress = FALSE))
write_json(out, "bayes_factor_tests.json", digits = NA, auto_unbox = TRUE,
           pretty = FALSE, na = "null")
