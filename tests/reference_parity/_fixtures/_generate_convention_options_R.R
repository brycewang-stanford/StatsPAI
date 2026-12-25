# spdep::localmoran(mlvar=), nonnest2::vuongtest and sphet::spreg. Run in this folder.
suppressPackageStartupMessages({library(spdep); library(nonnest2); library(jsonlite); library(sphet)})
d <- read.csv("convention_options_data.csv")
lw <- nb2listw(knn2nb(knearneigh(cbind(d$lon, d$lat), k = 5)), style = "W")
moran <- list()
for (mlvar in c(TRUE, FALSE)) for (cond in c(TRUE, FALSE)) {
  a <- localmoran(d$y, lw, mlvar = mlvar, conditional = cond)
  moran[[paste0("ddof", as.integer(!mlvar), "_", ifelse(cond, "conditional", "total"))]] <-
    list(I = a[, 1], E = a[, 2], V = a[, 3], Z = a[, 4], p = a[, 5])
}
m1 <- glm(count ~ x1, poisson, d)
m2 <- glm(count ~ x2 + d, poisson, d)
v <- vuongtest(m1, m2)
# the error model, on an outcome with spatial dependence, for W in two styles
sph <- list()
for (style in c("W", "B")) {
  l <- nb2listw(knn2nb(knearneigh(cbind(d$lon, d$lat), k = 5)), style = style)
  if (style == "B") l$weights <- lapply(l$weights, function(v) v / 8)      # rows sum to 5/8
  d$z <- d$y + 0.6 * lag.listw(l, d$y)
  f <- spreg(z ~ x1 + x2 + d, data = d, listw = l, model = "error", het = FALSE,
             control = list(rel.tol = 1e-15, x.tol = 1e-15, eval.max = 1000, iter.max = 1000))
  sph[[style]] <- list(b = as.numeric(coef(f)), V = as.matrix(f$var))
}
out <- list(moran = moran, sphet = sph,
  vuong = list(statistic = v$LRTstat, p_model1 = v$p_LRT$A, p_model2 = v$p_LRT$B),
  versions = list(R = as.character(getRversion()), spdep = as.character(packageVersion("spdep")),
                  nonnest2 = as.character(packageVersion("nonnest2")),
                  sphet = as.character(packageVersion("sphet"))))
writeLines(toJSON(out, digits = NA, auto_unbox = TRUE), "convention_options_R.json")
