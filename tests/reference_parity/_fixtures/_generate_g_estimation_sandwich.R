# Two-stage g-estimation, sandwich standard errors. The stacked estimating
# equations below are written from Robins (2004) and solved by geex, a general
# M-estimation package; drgee is run on the last stage alone.
#   Rscript _generate_g_estimation_sandwich.R   (in this folder)
suppressMessages({library(geex); library(drgee); library(jsonlite)})
d <- read.csv("g_estimation_sandwich_data.csv")
run <- function(modified) {
  blip <- function(v) if (modified) c(1, v) else 1
  q <- length(blip(0))
  eqs <- function(data) {
    x1 <- c(1, data$x1); x2 <- c(1, data$x1, data$a1, data$x2)
    b1 <- blip(data$x1); b2 <- blip(data$x2)
    a1 <- data$a1; a2 <- data$a2
    function(theta) {
      t2 <- theta[1:4]; g2 <- theta[5:8]; p2 <- theta[8 + 1:q]
      o <- 8 + q
      t1 <- theta[o + 1:2]; g1 <- theta[o + 3:4]; p1 <- theta[o + 4 + 1:q]
      e2 <- a2 - plogis(sum(x2 * t2)); e1 <- a1 - plogis(sum(x1 * t1))
      y1 <- data$y - a2 * sum(b2 * p2)
      r2 <- y1 - sum(x2 * g2); r1 <- y1 - sum(x1 * g1) - a1 * sum(b1 * p1)
      c(x2 * e2, x2 * r2, b2 * e2 * r2, x1 * e1, x1 * r1, b1 * e1 * r1)
    }
  }
  m <- m_estimate(eqs, d, root_control = setup_root_control(start = rep(0, 12 + 2 * q)))
  at <- c(12 + q + 1:q, 8 + 1:q)
  out <- list(coef = unname(coef(m))[at], se = unname(sqrt(diag(vcov(m))))[at])
  if (!modified) out$se_total <- sqrt(sum(vcov(m)[at, at]))
  out
}
dr <- drgee(oformula = y ~ x1 + a1 + x2, eformula = a2 ~ x1 + a1 + x2,
            elink = "logit", data = d)
out <- list(modified = run(TRUE), constant = run(FALSE),
            drgee = list(coef = unname(coef(dr)), se = sqrt(diag(vcov(dr)))[[1]]),
            versions = list(R = R.version.string, geex = format(packageVersion("geex")),
                            drgee = format(packageVersion("drgee"))))
writeLines(toJSON(out, digits = 15, auto_unbox = TRUE, pretty = TRUE),
           "g_estimation_sandwich_R.json")
