# R reference for sp.rd_diff_in_disc (first compared with Stata).
# Run from the repository root: Rscript tests/reference_parity/_fixtures/_generate_side_s1_rd_R.R
suppressPackageStartupMessages({library(rdrobust); library(sandwich); library(jsonlite)})
FIX <- "tests/reference_parity/_fixtures"
d <- read.csv(file.path(FIX, "rd_diff_in_disc.csv"))
h <- 0.6
pre <- rdrobust(d$y[d$post == 0], d$x[d$post == 0], h = h)
post <- rdrobust(d$y[d$post == 1], d$x[d$post == 1], h = h)
d$w <- pmax(0, 1 - abs(d$x) / h); d$T <- as.numeric(d$x >= 0)
s <- d[d$w > 0, ]
m <- lm(y ~ T * x * post, data = s, weights = w)
out <- list(
  h = h, rd_pre = pre$coef[1], rd_post = post$coef[1],
  b = unname(coef(m)["T:post"]), N = nobs(m),
  se_cluster = sqrt(vcovCL(m, cluster = s$site, type = "HC1")["T:post", "T:post"]),
  se_hc1 = sqrt(vcovHC(m, type = "HC1")["T:post", "T:post"]),
  meta = list(R = R.version.string, rdrobust = as.character(packageVersion("rdrobust")),
              sandwich = as.character(packageVersion("sandwich"))))
write_json(out, file.path(FIX, "side_s1_rd_R.json"), digits = I(17), auto_unbox = TRUE, pretty = TRUE)
