# R side of test_mediation_cmed_parity.py: package cmedR 0.1.1 (MIT), called
# as documented, with its default 1/99 censoring (R's type-7 quantiles).
# CMEDR_R is the package's R/ folder.
suppressPackageStartupMessages({
  library(dplyr); library(rlang); library(tidyr)
})
for (f in list.files(Sys.getenv("CMEDR_R"), full.names = TRUE)) {
  if (!grepl("data.R$", f)) source(f, encoding = "UTF-8-BOM")
}
df <- read.csv("mediation_cmed.csv")
# cmedR's arguments are named d and dstar: a column d would mask them
names(df)[names(df) == "d"] <- "trt"
out <- list()
keep <- function(tag, v) {
  for (k in names(v)) out[[paste(tag, k, sep = ",")]] <<- unname(v[[k]])
}
C <- c("x1", "x2")
two <- list("m1", "m2")
r <- ipwmed(df, "trt", c("m1", "m2"), "y", trt ~ x1 + x2,
  trt ~ m1 + m2 + x1 + x2)
keep("ipwmed", r[c("ATE", "NDE", "NIE")])
r <- ipwpath(df, "trt", two, "y", C)
keep("ipwpath", c(ATE = r$ATE, unlist(r$PSE)))
r <- mrmed(D = "trt", Y = "y", M = list("m2"), C = C,
  D_C_model = trt ~ x1 + x2, D_CM_model = trt ~ m2 + x1 + x2,
  Y_CD_model = y ~ trt + x1 + x2, Y_CDM_model = y ~ trt * m2 + x1 + x2,
  data = df)
v <- as.data.frame(r[[grep("^est", names(r))[1]]])
keep("mrmed", setNames(as.numeric(v[1, ]), sub("\\(.*", "", names(v))))
r <- mrpath(D = "trt", Y = "y", M = two, C = C, data = df,
  interaction_DM = TRUE)
keep("mrpath", c(ATE = r$ATE, unlist(r$PSE)))
con <- file("mediation_cmed_r.csv", "w")
writeLines(c("case,effect,estimate", sprintf("%s,%.17g", names(out),
  unlist(out))), con)
close(con)
cat(R.version.string, "\n")
