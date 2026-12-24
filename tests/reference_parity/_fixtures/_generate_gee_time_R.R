# sp.gee(gaps = "lag") and gaps = "position" against R (gee, geepack).
#
# gaps = "lag": no R function has Liang-Zeger's pooled lag-one moment with
# gaps in time. The working correlation alpha^|t_i - t_j| is passed to
# geepack::geeglm(corstr = "fixed"), and alpha is iterated here from the
# Pearson residuals, written out in base R. Coefficients and robust standard
# errors are geepack's.
# gaps = "position": gee::gee(corstr = "AR-M"), which reads rows as
# consecutive periods; units seen once are left out.
#
# Run from tests/reference_parity/_fixtures: Rscript _generate_gee_time_R.R
suppressMessages({library(gee); library(geepack); library(jsonlite)})
d <- read.csv("gee_time_data.csv")
d <- d[d$sample == "late", ]
d <- d[order(d$id, d$t), ]
rownames(d) <- NULL
rows <- split(seq_len(nrow(d)), d$id)

lagfit <- function(correct) {
  p <- 2; n <- nrow(d); alpha <- 0
  for (it in 1:200) {
    z <- unlist(lapply(rows, function(i) {
      if (length(i) < 2) return(NULL)
      k <- combn(i, 2); alpha^abs(d$t[k[1, ]] - d$t[k[2, ]])
    }))
    m <- geeglm(y ~ x, data = d, id = id, corstr = "fixed", zcor = matrix(z, ncol = 1),
                control = geese.control(epsilon = 1e-13, maxit = 500))
    r <- as.numeric(d$y - fitted(m))
    phi <- sum(r^2) / (n - correct * p)
    s <- 0; pairs <- 0
    for (i in rows) if (length(i) > 1) {
      k <- combn(i, 2); one <- abs(d$t[k[1, ]] - d$t[k[2, ]]) == 1
      s <- s + sum(r[k[1, one]] * r[k[2, one]]); pairs <- pairs + sum(one)
    }
    new <- s / ((pairs - correct * p) * phi)
    if (abs(new - alpha) < 1e-13) break
    alpha <- new
  }
  list(b = unname(coef(m)), se = unname(summary(m)$coefficients[, 2]), alpha = new, scale = phi)
}
# gee refuses AR-M with a cluster of one row
pairs <- d[d$id %in% names(which(table(d$id) > 1)), ]
capture.output(g <- gee(y ~ x, id = id, data = pairs, corstr = "AR-M", Mv = 1,
                        tol = 1e-12, maxiter = 500))
out <- list(
  versions = list(R = R.version.string, gee = as.character(packageVersion("gee")),
                  geepack = as.character(packageVersion("geepack"))),
  lag_corrected = lagfit(1), lag_plain = lagfit(0),
  position_ar_m = list(b = unname(g$coefficients),
                       se = unname(sqrt(diag(g$robust.variance))),
                       alpha = g$working.correlation[1, 2], scale = g$scale))
write_json(out, "gee_time_R.json", digits = NA, auto_unbox = TRUE, pretty = TRUE)
