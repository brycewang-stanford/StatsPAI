# Multivariate skew-t references: sn.   Writes skew_t_parity.json beside this file.
suppressMessages({library(sn); library(jsonlite)})
here <- dirname(sub("--file=", "", grep("--file=", commandArgs(), value = TRUE)))
n <- function(v) as.numeric(unlist(v))
xi <- c(.1, -.2); Om <- matrix(c(1, .4, .4, 2), 2); al <- c(1.5, -.8)
q <- rbind(c(0, 0), c(1, -2), c(3, 1), c(-4, 5))
out <- list(q = q, dst = dmst(q, xi, Om, al, 5), dsn = dmsn(q, xi, Om, al),
            pst = apply(q, 1, function(v) pmst(v, xi, Om, al, 5)),
            psn = apply(q, 1, function(v) pmsn(v, xi, Om, al)),
            mean = n(mean(makeSECdistr(list(xi, Om, al, 5), "ST"))),
            vcov = n(vcov(makeSECdistr(list(xi, Om, al, 5), "ST"))),
            u = list(pdf = dst(c(-1, 0, 2), .1, 1.3, 2, 4), cdf = pst(c(-1, 0, 2), .1, 1.3, 2, 4),
                     q = qst(c(.01, .5, .99), .1, 1.3, 2, 4, tol = 1e-12)))
a <- affineTransSECdistr(makeSECdistr(list(xi, Om, al, 5), "ST"), a = .5, A = matrix(c(.3, .7), 2, 1))
out$affine <- n(a@dp)
set.seed(1)
y <- round(rmst(500, xi, Om, al, 5), 6)
out$y <- y
for (f in c("ST", "SN")) {
  s <- selm(y ~ 1, family = f)
  out[[f]] <- list(dp = n(coef(s, "DP", vector = TRUE)), loglik = n(logLik(s)),
                   se = n(sqrt(diag(slot(s, "param.var")$dp))))
}
out$versions <- list(sn = as.character(packageVersion("sn")))
write_json(out, file.path(here, "skew_t_parity.json"), digits = 14, auto_unbox = TRUE)
