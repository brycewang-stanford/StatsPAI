# R rdhte 0.2.0 under three releases of rdrobust, on a running variable with
# repeated values, for sp.rdhte / sp.rdbwhte (rdrobust_version=). rdhte takes
# its bandwidths from the rdrobust that is installed.
#
#   Rscript _generate_rdhte_release_R.R [library with another rdrobust]
#
# Reads rd_iv_hte.csv; writes rdhte_release_R_<rdrobust version>.csv.

args <- commandArgs(trailingOnly = TRUE)
if (length(args)) .libPaths(c(args[1], .libPaths()))
suppressMessages({
  library(rdrobust)
  library(rdhte)
})
stopifnot(as.character(packageVersion("rdhte")) == "0.2.0")
f <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
here <- dirname(normalizePath(f))
release <- as.character(packageVersion("rdrobust"))

d <- read.csv(file.path(here, "rd_iv_hte.csv"))
d$x <- round(d$x, 2)
rows <- list()
cell <- 0
add <- function(moderator, a) {
  cell <<- cell + 1
  cov <- if (moderator == "zb") factor(d$zb) else d$z
  call <- c(list(y = d$y, x = d$x, covs.hte = cov), a)
  if (!is.null(a$cluster)) call$cluster <- d$cl
  quiet <- function(e) { invisible(capture.output(r <- suppressWarnings(e))); r }
  bw <- quiet(do.call(rdbwhte, call))
  fit <- quiet(do.call(rdhte, call))
  put <- function(what, v) rows[[length(rows) + 1]] <<- data.frame(
    cell = cell, moderator = moderator,
    kernel = if (is.null(a$kernel)) "tri" else a$kernel,
    vce = if (is.null(a$vce)) "" else a$vce,
    bwselect = if (is.null(a$bwselect)) "mserd" else a$bwselect,
    p = if (is.null(a$p)) 1 else a$p, cluster = !is.null(a$cluster),
    what = what, i = seq_along(v), value = as.numeric(v))
  put("h", t(bw$h))
  put("coef", fit$Estimate)
  put("coef_bc", fit$Estimate.bc)
  put("se_rb", fit$se.rb)
  if (moderator == "zb") {
    put("pv", fit$pv.rb)
    put("ci", t(fit$ci.rb))
  }
}
for (m in c("z", "zb")) {
  add(m, list())
  for (v in c("hc0", "hc1", "hc2")) add(m, list(vce = v))
  add(m, list(kernel = "uni"))
  add(m, list(kernel = "epa"))
  add(m, list(p = 2))
  add(m, list(bwselect = "msetwo"))
  add(m, list(bwselect = "cerrd"))
  add(m, list(cluster = TRUE))
}
out <- do.call(rbind, rows)
out$value <- formatC(out$value, digits = 17, format = "g")
write.csv(out, file.path(here, sprintf("rdhte_release_R_%s.csv", release)), row.names = FALSE)
cat(release, nrow(out), "rows\n")
