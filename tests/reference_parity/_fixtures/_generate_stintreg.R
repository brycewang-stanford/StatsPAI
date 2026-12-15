# Reference values for sp.stintreg: R survival::survreg (interval2),
# flexsurv::flexsurvreg (generalized gamma) and icenReg::ic_par.
# Run inside this folder:  Rscript _generate_stintreg.R
lib <- path.expand("~/.cache/statspai-refs/Rlib")
if (dir.exists(lib)) .libPaths(c(lib, .libPaths()))
suppressPackageStartupMessages({
  library(survival)
  library(flexsurv)
  library(icenReg)
})
d <- read.csv("stintreg_data.csv")
out <- list()
add <- function(spec, stat, term, value) {
  out[[length(out) + 1]] <<- data.frame(
    spec = spec, stat = stat, term = term,
    value = formatC(as.numeric(value), digits = 17, format = "g")
  )
}
s <- with(d, Surv(lo, hi, type = "interval2"))
for (dist in c("exponential", "weibull", "lognormal", "loglogistic")) {
  m <- survreg(s ~ x1 + x2, data = d, dist = dist,
               control = survreg.control(rel.tolerance = 1e-14, maxiter = 100))
  se <- sqrt(diag(vcov(m)))
  nm <- c("_cons", "x1", "x2", if (dist != "exponential") "log(sigma)")
  est <- c(coef(m), if (dist != "exponential") log(m$scale))
  add(paste0("survreg_", dist), "b", nm, est)
  add(paste0("survreg_", dist), "se", nm, se)
  add(paste0("survreg_", dist), "ll", "", m$loglik[2])
}
fs <- flexsurvreg(s ~ x1 + x2, data = d, dist = "gengamma",
                  control = list(reltol = 1e-15, maxit = 5000, ndeps = rep(1e-5, 5)))
add("flexsurv_ggamma", "b", c("_cons", "log(sigma)", "kappa", "x1", "x2"),
    fs$res.t[, "est"])
add("flexsurv_ggamma", "ll", "", fs$loglik)
ph <- ic_par(cbind(ifelse(is.na(lo), 0, lo), ifelse(is.na(hi), Inf, hi)) ~ x1 + x2,
             data = d, model = "ph", dist = "weibull")
add("icenReg_weibull_ph", "b", names(coef(ph)), coef(ph))
add("icenReg_weibull_ph", "ll", "", ph$llk)
add("version", "survival", "", NA)
res <- do.call(rbind, out)
res <- res[res$spec != "version", ]
write.csv(res, "stintreg_r.csv", row.names = FALSE, quote = FALSE)
cat(R.version.string, "survival", as.character(packageVersion("survival")),
    "flexsurv", as.character(packageVersion("flexsurv")),
    "icenReg", as.character(packageVersion("icenReg")), "\n")
