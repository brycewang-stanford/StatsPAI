# R rdrobust 4.1.4 on the Senate data with covariates.
# Usage: Rscript _generate_rd_release_414_R.R senate_covs.csv out.csv [lib]
a <- commandArgs(TRUE)
if (length(a) > 2) .libPaths(c(a[3], .libPaths()))
suppressMessages(library(rdrobust))
stopifnot(packageVersion("rdrobust") == "4.1.4")
d <- read.csv(a[1])
out <- list()
add <- function(id, ...) {
  m <- suppressWarnings(rdrobust(d$y, d$x, ...))
  out[[length(out) + 1]] <<- data.frame(
    id, h = m$bws[1, 1], b = m$bws[2, 1], coef_cl = m$coef[1], coef_bc = m$coef[2],
    se_cl = m$se[1], se_rb = m$se[3])
}
set <- list(nn = list(vce = "nn"), hc1 = list(vce = "hc1"), hc2 = list(vce = "hc2"),
            cr1 = list(vce = "cr1", cluster = d$state_id),
            cr2 = list(vce = "cr2", cluster = d$state_id))
Z <- d[, c("class", "termshouse", "termssenate")]
for (v in names(set)) {
  do.call(add, c(list(paste0(v, "_auto")), set[[v]]))
  do.call(add, c(list(paste0(v, "_h5b50"), h = 5, b = 50), set[[v]]))
  do.call(add, c(list(paste0(v, "_h50b20"), h = 50, b = 20), set[[v]]))
  do.call(add, c(list(paste0(v, "_covs"), covs = Z), set[[v]]))
  do.call(add, c(list(paste0(v, "_p2uni"), p = 2, kernel = "uni"), set[[v]]))
}
r <- do.call(rbind, out)
for (k in names(r)[-1]) r[[k]] <- sprintf("%.16g", r[[k]])
write.csv(r, a[2], row.names = FALSE, quote = FALSE)
# CR2 with h > b in other units of x: a standard error in units of y must not
# move, and R's does. Written beside the main file.
u <- do.call(rbind, lapply(c(0.01, 1, 3, 100), function(k) {
  m <- suppressWarnings(rdrobust(d$y, d$x * k, h = 50 * k, b = 20 * k, vce = "cr2",
                                 cluster = d$state_id))
  data.frame(scale = k, se_cl = sprintf("%.16g", m$se[1]), se_rb = sprintf("%.16g", m$se[3]))
}))
write.csv(u, sub("[.]csv$", "_cr2_units.csv", a[2]), row.names = FALSE, quote = FALSE)
