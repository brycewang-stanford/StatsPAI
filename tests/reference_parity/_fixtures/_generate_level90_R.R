#!/usr/bin/env Rscript
# 90% intervals of panel and IV fits, for sp.panel / sp.iv / sp.ivreg (alpha = 0.1).
# Run from the repository root:
#   Rscript tests/reference_parity/_fixtures/_generate_level90_R.R
suppressPackageStartupMessages({library(fixest); library(plm); library(ivreg)})
dir <- "tests/reference_parity/_fixtures"
d <- read.csv(file.path(dir, "level90_panel.csv"))
ci <- function(m, level) unname(as.numeric(as.matrix(confint(m, "x", level = level))[1, ]))
p <- pdata.frame(d, index = c("i", "t"))
fits <- list(
  panel_fe = feols(y ~ x | i, d, vcov = "iid"),
  panel_twoway = feols(y ~ x | i + t, d, vcov = "iid"),
  panel_pooled = lm(y ~ x, d),
  panel_re = plm(y ~ x, p, model = "random"),
  iv_2sls = ivreg(y ~ x + w | z1 + z2 + w, data = d),
  iv_2sls_fixest = feols(y ~ w | x ~ z1 + z2, d, vcov = "iid")
)
rows <- do.call(rbind, lapply(names(fits), function(n) {
  m <- fits[[n]]
  g <- function(l) if (n == "iv_2sls_fixest")
    unname(as.numeric(confint(m, "fit_x", level = l)[1, ])) else ci(m, l)
  a <- g(0.90); b <- g(0.99)
  data.frame(case = n, low90 = a[1], high90 = a[2], low99 = b[1], high99 = b[2])
}))
num <- names(rows)[-1]
rows[num] <- lapply(rows[num], function(v) sprintf("%.17g", v))
write.csv(rows, file.path(dir, "level90_R.csv"), row.names = FALSE, quote = FALSE)
cat(R.version.string, "fixest", as.character(packageVersion("fixest")), "plm",
    as.character(packageVersion("plm")), "ivreg", as.character(packageVersion("ivreg")), "\n")
