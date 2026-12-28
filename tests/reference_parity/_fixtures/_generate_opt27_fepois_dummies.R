# Poisson with the absorbed effects written out as dummies: R glm() run to the
# end and sandwich, the exact standard errors that sp.fepois absorbs its way to.
# Rscript tests/reference_parity/_fixtures/_generate_opt27_fepois_dummies.R (repo root)
# Data: opt27_fixest.csv
suppressMessages({library(sandwich); library(jsonlite)})
here <- "tests/reference_parity/_fixtures/"
d <- read.csv(paste0(here, "opt27_fixest.csv"))
out <- list()
for (w in c("none", "w")) for (fe in c("ind", "ind + year")) {
  k <- na.omit(d[, c("c", "x1", "x2", "firm", "ind", "year", "w")])
  k$ind <- factor(k$ind); k$year <- factor(k$year)
  k$wt <- if (w == "w") k$w else 1
  m <- suppressWarnings(glm(as.formula(paste("c ~ x1 + x2 +", fe)), data = k,
    family = poisson, weights = wt, control = glm.control(epsilon = 1e-15, maxit = 100)))
  pick <- function(V) unname(sqrt(diag(V))[c("x1", "x2")])
  out[[length(out) + 1]] <- list(w = w, fe = fe, n = nobs(m),
    coef = unname(coef(m)[c("x1", "x2")]), iid = pick(vcov(m)),
    hetero = pick(vcovHC(m, type = "HC0")),
    firm = pick(vcovCL(m, cluster = ~firm, type = "HC0", cadjust = FALSE)))
}
write_json(list(version = R.version.string, rows = out),
           paste0(here, "opt27_fepois_dummies_R.json"), auto_unbox = TRUE, digits = 16)
