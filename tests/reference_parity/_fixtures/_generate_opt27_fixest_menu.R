# Bias-reduced and spatial variances on data with missing rows, weights and
# singletons.
# Rscript tests/reference_parity/_fixtures/_generate_opt27_fixest_menu.R (root)
suppressMessages({library(clubSandwich); library(fixest); library(jsonlite)})
setFixest_nthreads(1)
here <- "tests/reference_parity/_fixtures/"
d <- read.csv(paste0(here, "opt27_fixest.csv"))
pick <- function(V) unname(sqrt(diag(V))[c("x1", "x2")])
out <- list()
full <- na.omit(d[, c("y", "x1", "x2", "w", "firm", "ind", "year")])
many <- full[ave(full$firm, full$firm, FUN = length) > 1, ]
for (w in c("none", "w")) for (fe in c("none", "firm", "year")) {
  ols <- if (fe == "firm") many else full
  f <- switch(fe, none = y ~ x1 + x2, firm = y ~ x1 + x2 + factor(firm),
              year = y ~ x1 + x2 + factor(year))
  m <- if (w == "w") lm(f, ols, weights = w) else lm(f, ols)
  # weighted CR2 is Stata's (opt27_fixest_menu_Stata.csv): clubSandwich uses the
  # symmetric adjustment there. No CR3 of the firm dummies: they are nested in
  # the industries, and that matrix is singular.
  for (ty in c(if (w == "none") "CR2", if (fe != "firm") "CR3")) {
    V <- vcovCR(m, cluster = ols$ind, type = ty)
    out$ols[[w]][[fe]][[ty]] <- list(coef = unname(coef(m)[c("x1", "x2")]), se = pick(V))
  }
}
glmc <- glm.control(epsilon = 1e-14, maxit = 100)
for (k in c("poisson", "logit")) {
  v <- if (k == "poisson") "c" else "b"
  dd <- na.omit(d[, c(v, "x1", "x2", "ind", "lat", "lon")])
  m <- glm(as.formula(paste(v, "~ x1 + x2")), dd, control = glmc,
           family = if (k == "poisson") poisson else binomial)
  for (ty in c("CR2", "CR3"))
    out[[k]][[ty]] <- pick(vcovCR(m, cluster = dd$ind, type = ty))
  # fixest: conleyreg stops its logit 1e-8 from the optimum and its errors 1e-4
  g <- feglm(as.formula(paste(v, "~ x1 + x2")), dd, glm.tol = 1e-12,
             family = if (k == "poisson") poisson() else binomial("logit"))
  s <- se(g, vcov = vcov_conley(lat = "lat", lon = "lon", cutoff = 100,
                                distance = "spherical"),
          ssc = ssc(K.adj = FALSE, G.adj = FALSE))
  out[[k]]$conley <- unname(s[c("x1", "x2")])
}
# a coordinate missing on every ninth row: given with the fit, fixest leaves the
# rows out of the estimation too (acreg stops)
d$lat[seq(1, nrow(d), 9)] <- NA
for (fe in c("none", "firm")) {
  m <- feols(if (fe == "none") y ~ x1 + x2 else y ~ x1 + x2 | firm, d,
             fixef.tol = 3e-12, fixef.rm = "singleton",
             vcov = vcov_conley(lat = "lat", lon = "lon", cutoff = 100,
                                distance = "spherical"),
             ssc = ssc(K.adj = FALSE, G.adj = FALSE))
  out$missing_lat[[fe]] <- list(n = nobs(m), coef = unname(coef(m)), se = unname(se(m)[names(coef(m))]))
}
write_json(out, paste0(here, "opt27_fixest_menu_R.json"), auto_unbox = TRUE, digits = 16)
