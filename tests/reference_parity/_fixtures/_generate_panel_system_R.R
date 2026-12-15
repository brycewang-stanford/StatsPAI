# R plm on panel_ec_data.csv: instrument sets and variance components of
# error-components IV, and systems of equations (plm with a list).
#   Rscript _generate_panel_system_R.R      (plm 2.6.7, jsonlite)
suppressMessages({library(plm); library(jsonlite)})
args <- commandArgs(trailingOnly = FALSE)
here <- dirname(sub("^--file=", "", args[grep("^--file=", args)]))
d <- read.csv(file.path(here, "panel_ec_data.csv"))
ix <- c("id", "t")
out <- list(plm = as.character(packageVersion("plm")))

iv <- function(data, rm, im, parts) {
  # plm refuses amemiya / nerlove with a regressor constant within units
  f <- if (rm != "swar" && parts == 2) y1 ~ y2 + x1 + x2 | x1 + x2 + x3 + x4
  else if (rm != "swar") y1 ~ y2 + x1 + x2 | x1 + x2 + x3 | x4
  else y1 ~ y2 + x1 + x2 + w | x1 + x2 + w + x3 + x4
  m <- plm(f, data = data, index = ix, model = "random",
           random.method = rm, inst.method = im)
  list(coef = unname(coef(m)), se = unname(sqrt(diag(vcov(m)))),
       sigma2 = unname(ercomp(m)$sigma2))
}
keep <- d[d$keep == 1, ]
for (rm in c("swar", "walhus", "amemiya", "nerlove"))
  out$iv[[paste("full", rm, "bvk", 2)]] <- iv(d, rm, "bvk", 2)
for (im in c("baltagi", "am", "bms"))
  out$iv[[paste("full", "swar", im, 2)]] <- iv(d, "swar", im, 2)
for (im in c("baltagi", "am", "bms"))
  out$iv[[paste("full", "nerlove", im, 3)]] <- iv(d, "nerlove", im, 3)
for (rm in c("walhus", "amemiya", "nerlove"))
  out$iv[[paste("keep", rm, "bvk", 2)]] <- iv(keep, rm, "bvk", 2)

pack <- function(m) list(
  coef = unname(coef(m)), se = unname(sqrt(diag(vcov(m)))),
  id = if (is.list(m$vcovsys)) unname(m$vcovsys$id),
  idios = if (is.list(m$vcovsys)) unname(m$vcovsys$idios) else unname(m$vcovsys))
out$system$fe <- pack(plm(list(a = y1 ~ x1 + x2, b = y2 ~ x3 + x4),
                          data = d, index = ix, model = "within"))
out$system$re <- pack(plm(list(a = y1 ~ x1 + x2 + w, b = y2 ~ x3 + x4),
                          data = d, index = ix, model = "random"))
out$system$ec3sls <- pack(plm(
  list(a = y1 ~ y2 + x1 + x2 + w | x1 + x2 + w + x3 + x4,
       b = y2 ~ y1 + x3 + x4 | x1 + x2 + w + x3 + x4),
  data = d, index = ix, model = "random", inst.method = "baltagi"))
out$system$ec3sls_within <- pack(plm(
  list(a = y1 ~ y2 + x1 + x2 + w | x1 + x2 + w + x3 | x4,
       b = y2 ~ y1 + x3 + x4 | x1 + x2 + w + x3 | x4),
  data = d, index = ix, model = "random", inst.method = "baltagi"))
# a:x1 = b:x3 and a:x2 + b:x4 = 0
R <- matrix(0, 2, 7); R[1, 2] <- 1; R[1, 6] <- -1; R[2, 3] <- 1; R[2, 7] <- 1
out$system$re_restricted <- pack(plm(
  list(a = y1 ~ x1 + x2 + w, b = y2 ~ x3 + x4),
  data = d, index = ix, model = "random", restrict.matrix = R))
write(toJSON(out, digits = 14, auto_unbox = TRUE, pretty = TRUE),
      file.path(here, "panel_system_R.json"))
