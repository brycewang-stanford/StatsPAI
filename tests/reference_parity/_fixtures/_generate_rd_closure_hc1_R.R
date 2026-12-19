# HC1 standard errors of the kernel-weighted local-linear fits behind
# sp.kink_unified, sp.rd_multi_score, sp.rd_interference and the CDF part of
# sp.rd_distribution: lm(weights = K) on the rows of positive weight, then
# sandwich::vcovHC(type = "HC1").
#   python tests/reference_parity/_fixtures/_generate_rd_closure_data.py
#   R_LIBS=~/.statspai-rlib-rd411 Rscript \
#     tests/reference_parity/_fixtures/_generate_rd_closure_hc1_R.R
suppressPackageStartupMessages({ library(sandwich); library(jsonlite) })
.a <- commandArgs(trailingOnly = FALSE)
.f <- sub("^--file=", "", .a[grep("^--file=", .a)])
HERE <- if (length(.f)) dirname(normalizePath(.f[1])) else "."
d <- read.csv(file.path(HERE, "rd_closure.csv"))
tri <- function(u) pmax(0, 1 - abs(u))
hc1 <- function(m, nm) unname(sqrt(diag(vcovHC(m, type = "HC1")))[nm])
out <- list()

kink <- function(h) {
  w <- tri(d$x / h); s <- d[w > 0, ]; s$w <- w[w > 0]; s$t <- as.numeric(s$x >= 0)
  m <- lm(y ~ x + t + t:x, data = s, weights = w)
  list(h = h, n = nrow(s), jump = unname(coef(m)["t"]), kink = unname(coef(m)["x:t"]),
       se_jump = hc1(m, "t"), se_kink = hc1(m, "x:t"))
}
iqr <- as.numeric(diff(quantile(d$x, c(0.25, 0.75), type = 7)))
out$kink <- list(default = kink(iqr), h04 = kink(0.4))

multi <- function(h) {
  dist <- pmin(d$x, d$x2); w <- tri(dist / h)
  s <- d[w > 0, ]; s$w <- w[w > 0]; s$t <- as.numeric(pmin(s$x, s$x2) >= 0)
  m <- lm(y2 ~ x + x2 + t + t:x + t:x2, data = s, weights = w)
  list(h = h, n = nrow(s), effect = unname(coef(m)["t"]), se = hc1(m, "t"))
}
iqr2 <- median(c(iqr, as.numeric(diff(quantile(d$x2, c(0.25, 0.75), type = 7)))))
out$multi_score <- list(default = multi(iqr2), h05 = multi(0.5))

side <- function(v, h) {
  w <- tri(v / h); s <- data.frame(y = d$y, r = v, w = w)[w > 0, ]
  s$t <- as.numeric(s$r >= 0)
  m <- lm(y ~ r + t + t:r, data = s, weights = w)
  list(n = nrow(s), effect = unname(coef(m)["t"]), se = hc1(m, "t"))
}
out$interference <- list(h = 0.5, direct = side(d$x, 0.5), spillover = side(d$xn, 0.5))

probs <- c(0.1, 0.25, 0.5, 0.75, 0.9)
dist <- function(h, kern) {
  yq <- as.numeric(quantile(d$y, probs, type = 7))
  w <- if (kern == "triangular") pmax(0, 1 - abs(d$x) / h) else
    0.75 * pmax(0, 1 - (d$x / h)^2)
  s <- d[w > 0, ]; s$w <- w[w > 0]; s$t <- as.numeric(s$x >= 0)
  rows <- lapply(yq, function(v) {
    s$ind <- as.numeric(s$y <= v)
    m <- lm(ind ~ x + t + t:x, data = s, weights = w)
    list(y_q = v, jump = unname(coef(m)["t"]), se_jump = hc1(m, "t"))
  })
  list(h = h, kernel = kern, n = nrow(s), rows = rows)
}
out$dist <- list(default = dist(iqr, "triangular"), h05 = dist(0.5, "triangular"),
                 epa = dist(0.4, "epanechnikov"))

out$`_meta` <- list(
  generated_by = "_generate_rd_closure_hc1_R.R", data = "rd_closure.csv",
  R = R.version.string, sandwich = as.character(packageVersion("sandwich")))
writeLines(toJSON(out, auto_unbox = TRUE, digits = I(17), pretty = TRUE),
           file.path(HERE, "rd_closure_hc1_R.json"))
