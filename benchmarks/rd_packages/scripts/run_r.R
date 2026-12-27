# Reference runs: R rdrobust (version chosen by the library path) and R rddensity.
# Usage: Rscript run_r.R <data dir> <R library> <skip density: 0 or 1>
a <- commandArgs(trailingOnly = TRUE); dir <- a[1]
.libPaths(c(a[2], .libPaths()))
suppressPackageStartupMessages({library(rdrobust); library(rddensity)})
cat(R.version.string, "\nrdrobust", as.character(packageVersion("rdrobust")),
    "\nrddensity", as.character(packageVersion("rddensity")), "\n")
f <- function(v) paste(sprintf("%.12g", v), collapse = ",")
show <- function(name, r) cat(sprintf("RESULT %s h=%s b=%s conv=%s se_conv=%s rob=%s se_rob=%s ci=%s nh=%s\n",
  name, f(r$bws[1, 1:2]), f(r$bws[2, 1:2]), f(r$coef[1]), f(r$se[1]), f(r$coef[3]), f(r$se[3]), f(r$ci[3, ]), f(r$N_h)))
run <- function(name, expr) {
  r <- tryCatch(withCallingHandlers(expr, warning = function(w) {
    cat("WARNING", name, conditionMessage(w), "\n"); invokeRestart("muffleWarning") }),
    error = function(e) { cat("ERROR", name, conditionMessage(e), "\n"); NULL })
  if (!is.null(r)) show(name, r)
}
s <- read.csv(file.path(dir, "senate.csv")); sc <- read.csv(file.path(dir, "senate_covs.csv"))
Z <- as.matrix(sc[, c("class", "termshouse", "termssenate")])
run("senate", rdrobust(s$y, s$x))
run("senate_covs", rdrobust(sc$y, sc$x, covs = Z))
run("senate_cluster", rdrobust(sc$y, sc$x, cluster = sc$state_id))
run("senate_kink", rdrobust(s$y, s$x, deriv = 1, p = 2))
run("senate_hc1", rdrobust(s$y, s$x, vce = "hc1"))
run("senate_uniform_h", rdrobust(s$y, s$x, kernel = "uniform", h = 17.75, b = 17.75, vce = "hc1"))
if (a[3] == "0") {
  d <- rddensity(s$x)
  cat(sprintf("DENSITY senate t=%s p=%s h=%s\n", f(d$test$t_jk), f(d$test$p_jk), f(c(d$h$left, d$h$right))))
}
r <- read.csv(file.path(dir, "rcp.csv"))
run("rcp_fuzzy", rdrobust(r$y, r$x, fuzzy = r$d))
run("rcp_fuzzy_covs", rdrobust(r$y, r$x, fuzzy = r$d, covs = r$family_size))
m <- read.csv(file.path(dir, "mortgages.csv"))
run("mortgages_fuzzy", rdrobust(m$y, m$x, fuzzy = m$d))
run("mortgages_fuzzy_h12", rdrobust(m$y, m$x, fuzzy = m$d, h = 12, b = 12))
