# The bandwidth search of RDHonest under changes of the data in the last digit.
# Data: rd_iv_hte.csv. Run: Rscript _generate_rdhonest_two_optima_R.R
# RDHonest 1.0.1 as a black box. A setting is written out when its estimate
# takes more than one value over 30 such changes.
suppressMessages({ library(RDHonest); library(jsonlite) })
f <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
here <- dirname(normalizePath(f))
d <- read.csv(file.path(here, "rd_iv_hte.csv")); set.seed(1)
nudge <- function(v) v * (1 + sample(-2:2, length(v), TRUE) * 1.12e-16)
grab <- function(r) as.list(r$coefficients[c("estimate", "std.error",
  "maximum.bias", "conf.low", "conf.high", "bandwidth")])
out <- list()
for (k in c("triangular", "epanechnikov", "uniform"))
  for (o in c("MSE", "FLCI", "OCI")) for (s in c("H", "T")) {
    fits <- lapply(0:30, function(j) {
      e <- d
      if (j) { e$x <- nudge(e$x); e$y <- nudge(e$y) }
      grab(RDHonest(y ~ x, data = e, M = 2, kern = k, opt.criterion = o,
                    sclass = s, alpha = 0.1))
    })
    est <- signif(sapply(fits, `[[`, "estimate"), 6)
    if (length(unique(est)) > 1) {
      key <- paste(k, o, s, sep = "_")
      print(key); print(table(est))
      out[[key]] <- unname(fits[!duplicated(est)])
    }
  }
write_json(out, file.path(here, "rdhonest_two_optima_R.json"), auto_unbox = TRUE,
           digits = NA, pretty = TRUE)
