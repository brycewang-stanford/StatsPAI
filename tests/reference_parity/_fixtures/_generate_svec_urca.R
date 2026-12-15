# Structural VECM (vars::SVEC), partially known cointegration space
# (urca::bh6lrtest) and the Luetkepohl-Saikkonen-Trenkler test
# (urca::cajolst) on the p, q, r series of var_dynamic_data.csv.
# Run in this folder: Rscript _generate_svec_urca.R
suppressPackageStartupMessages({library(vars); library(urca); library(jsonlite)})
quiet <- function(expr) { sink(tempfile()); on.exit(sink()); force(expr) }
d <- read.csv("var_dynamic_data.csv")[1:120, c("p", "q", "r")]
out <- list(versions = list(vars = as.character(packageVersion("vars")),
  urca = as.character(packageVersion("urca")), R = R.version.string))
pack <- function(m) list(SR = unname(m$SR), LR = unname(m$LR), SRse = unname(m$SRse),
  LRse = unname(m$LRse), Sigma.U = unname(m$Sigma.U),
  over = if (is.null(m$LRover)) NULL else
    list(stat = as.numeric(m$LRover$statistic), df = as.numeric(m$LRover$parameter),
         p = as.numeric(m$LRover$p.value)))
jo <- ca.jo(d, type = "trace", ecdet = "none", K = 3, spec = "transitory")
jc <- ca.jo(d, type = "trace", ecdet = "const", K = 3, spec = "transitory")
jt <- ca.jo(d, type = "trace", ecdet = "trend", K = 3, spec = "transitory")
SR <- matrix(NA, 3, 3); LR <- matrix(NA, 3, 3)
LR[, 3] <- 0; SR[1, 2] <- 0
opt <- function(...) quiet(SVEC(..., r = 1, max.iter = 500, conv.crit = 1e-12, maxls = 100))
out$just <- pack(opt(jo, LR = LR, SR = SR))
out$just_const <- pack(opt(jc, LR = LR, SR = SR))
out$just_trend <- pack(opt(jt, LR = LR, SR = SR))
SR2 <- SR; SR2[3, 2] <- 0; LR2 <- LR; LR2[1, 2] <- 0; SR2[1, 2] <- NA
out$over <- pack(opt(jo, LR = LR2, SR = SR2, lrtest = TRUE))
set.seed(5); b <- opt(jo, LR = LR, SR = SR, boot = TRUE, runs = 400)
out$boot <- list(SRse = unname(b$SRse), LRse = unname(b$LRse))
# bh6: r1 = 1 of r relations in span(H), the rest free
d4 <- read.csv("var_dynamic_data.csv")[1:120, c("p", "q", "r", "a")]
j4 <- ca.jo(d4, type = "trace", ecdet = "none", K = 2, spec = "transitory")
H4 <- matrix(c(1, -1, 1, 0, 0, 0, 0, 1), 4, 2); Hc <- matrix(c(1, -1, 1, 0, 0, 0, 0, 1), 4, 2)
bh <- function(z, H, r, r1) {
  m <- quiet(bh6lrtest(z, H = H, r = r, r1 = r1, conv.val = 1e-12, max.iter = 5000))
  list(stat = m@teststat, p = m@pval, lambda = m@lambda)
}
out$bh6 <- list(none = bh(j4, H4, 2, 1), const = bh(jc, Hc, 2, 1))
lst <- function(trend, K) {
  m <- quiet(cajolst(d, trend = trend, K = K))
  list(stat = m@teststat, cval = unname(m@cval), bp = m@bp, lambda = m@lambda,
       yhat = head(unname(m@x), 2))
}
out$lst <- list(trend2 = lst(TRUE, 2), const2 = lst(FALSE, 2), trend3 = lst(TRUE, 3), const3 = lst(FALSE, 3))
write_json(out, "svec_urca.json", digits = 17, auto_unbox = TRUE, matrix = "rowmajor", null = "null")
