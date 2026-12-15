# Extreme value references: evir, ismev, extRemes, evd, fExtremes, lmom.
# Rscript _generate_evt_parity.R   (writes evt_parity.json beside this file)
suppressMessages({
  library(evir); library(ismev); library(fExtremes); library(evd)
  library(lmom); library(extRemes); library(jsonlite)
})
here <- dirname(sub("--file=", "", grep("--file=", commandArgs(), value = TRUE)))
n <- as.numeric
set.seed(5)
x <- round(rt(2000, 4), 6)
x[100:104] <- c(4.1, 5.2, 4.4, 1, 6)   # a cluster
out <- list(x = x)

p <- evir::gpd(x, threshold = 1.5, method = "pwm")
out$gpd_pwm <- list(est = n(p$par.ests), vcov = n(p$varcov))
m <- evir::gpd(x, threshold = 1.5)
out$gpd_risk <- evir::riskmeasures(m, c(.5, .9, .95, .99))

block <- matrix(x, 20)
mx <- apply(block, 2, max)
out$samlmu <- n(lmom::samlmu(mx, 5))
out$gev_pwm <- n(lmom::pelgev(lmom::samlmu(mx)))       # xi, alpha, k = -shape
top <- t(apply(block, 2, function(z) sort(z, decreasing = TRUE)[1:4]))
rl <- function(tab, r) {
  k <- ismev::rlarg.fit(tab, r = r, show = FALSE, method = "BFGS", maxit = 1e5)
  list(est = n(k$mle), se = n(k$se), nllh = k$nllh)
}
out$rlarg <- list(r1 = rl(top, 1), r2 = rl(top, 2), r4 = rl(top, 4))
holes <- top
holes[4, 3:4] <- NA
out$rlarg_missing <- rl(holes, 4)

fe <- extRemes::fevd(x, threshold = 1.5, type = "PP", time.units = "250/year",
                     optim.args = list(method = "BFGS",
                                       control = list(reltol = 1e-15, maxit = 5000)))
out$pp <- list(est = n(fe$results$par), nllh = n(fe$results$value),
               se = n(sqrt(diag(solve(fe$results$hessian)))))
fp <- evd::fpot(x, 1.5, npp = 250, mper = 20,
                control = list(reltol = 1e-14, maxit = 5000))
out$fpot <- list(est = n(fp$estimate), se = n(fp$std.err),
                 ci = n(confint(profile(fp, which = "rlevel", conf = .95, mesh = .02))))
fg <- evd::fgev(mx, prob = 1 / 20, control = list(reltol = 1e-14, maxit = 5000))
out$fgev <- list(est = n(fg$estimate), se = n(fg$std.err),
                 ci = n(confint(profile(fg, which = "quantile", mesh = .02))))
for (r in c(1, 3)) {
  cl <- evd::clusters(x, 1.5, r = r, cmax = TRUE)
  out[[paste0("clusters", r)]] <- n(cl)
}
d <- extRemes::decluster(x, 1.5, method = "intervals")
out$auto <- n(attr(d, "clusters"))
out$auto <- max(out$auto)
out$versions <- sapply(c("evir", "ismev", "fExtremes", "evd", "lmom", "extRemes"),
                       function(k) as.character(packageVersion(k)))
write_json(out, file.path(here, "evt_parity.json"), digits = 14, auto_unbox = TRUE)
