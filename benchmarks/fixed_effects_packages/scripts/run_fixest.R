# R reference. Usage: Rscript run_fixest.R DATADIR
suppressMessages(library(fixest))
setFixest_nthreads(2)
setFixest_notes(FALSE)
dir <- commandArgs(TRUE)[1]
D <- list(castle = read.csv(file.path(dir, "castle.csv")),
          jobs = read.csv(file.path(dir, "jobs.csv")),
          jobs_single = read.csv(file.path(dir, "jobs_single.csv")))
cat("R", as.character(getRversion()), "fixest", as.character(packageVersion("fixest")), "\n")
out <- function(pkg, id, m, v) {
  s <- summary(m, vcov = v)
  ct <- coeftable(s)
  cat(sprintf("RESULT|%s|%s|%.15g|%.15g|%d|\n", pkg, id, ct[v0, 1], ct[v0, 2], nobs(m)))
}
run <- function(pkg, tight) {
  ols <- function(f, d, ...) if (tight) feols(f, D[[d]], fixef.tol = 1e-11, fixef.iter = 1e5, ...) else feols(f, D[[d]], ...)
  poi <- function(f, d, ...) if (tight) fepois(f, D[[d]], fixef.tol = 1e-11, glm.tol = 1e-12, glm.iter = 200, ...) else fepois(f, D[[d]], ...)
  v0 <<- "post"
  m <- ols(l_homicide ~ post | sid, "castle"); out(pkg, "castle_1way_iid", m, "iid")
  m <- ols(l_homicide ~ post | sid + year, "castle")
  out(pkg, "castle_2way_iid", m, "iid"); out(pkg, "castle_2way_hc1", m, "hetero")
  out(pkg, "castle_2way_cl", m, ~sid); out(pkg, "castle_2way_cl2", m, ~sid + year)
  m <- ols(l_homicide ~ post | sid + year, "castle", weights = ~popwt); out(pkg, "castle_wt_cl", m, ~sid)
  m <- ols(l_homicide ~ post | sid + region^year, "castle")
  out(pkg, "castle_regyear_cl", m, ~sid); out(pkg, "castle_regyear_iid", m, "iid")
  m <- poi(homicide ~ post | sid + year, "castle"); out(pkg, "castle_pois_cl", m, ~sid)
  v0 <<- "x1"
  m <- ols(y ~ x1 + x2 | worker + firm + year, "jobs")
  out(pkg, "jobs_3way_iid", m, "iid"); out(pkg, "jobs_3way_hc1", m, "hetero")
  out(pkg, "jobs_3way_cl", m, ~firm); out(pkg, "jobs_3way_cl2", m, ~worker + firm)
  m <- ols(y ~ x1 + x2 | worker + firm + year, "jobs", weights = ~w); out(pkg, "jobs_3way_wt_cl", m, ~firm)
  v0 <<- "fit_d"
  m <- ols(y ~ x1 + x2 | worker + year | d ~ z, "jobs")
  out(pkg, "jobs_iv_hc1", m, "hetero"); out(pkg, "jobs_iv_cl", m, ~firm)
  v0 <<- "x1"
  m <- poi(count ~ x1 + x2 | worker + year, "jobs")
  out(pkg, "jobs_pois_iid", m, "iid"); out(pkg, "jobs_pois_hc1", m, "hetero"); out(pkg, "jobs_pois_cl", m, ~firm)
  m <- ols(y ~ x1 + x2 | worker + year, "jobs_single")
  out(pkg, "jobs_single_iid", m, "iid"); out(pkg, "jobs_single_cl", m, ~worker)
}
v0 <- "post"
run("fixest", TRUE)
run("fixest_default", FALSE)
cat("default fixef.rm argument of feols:", deparse(formals(feols)$fixef.rm), "\n")
