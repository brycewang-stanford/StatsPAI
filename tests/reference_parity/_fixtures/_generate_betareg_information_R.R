# R reference for tests/reference_parity/test_betareg_information_parity.py.
# betareg's default standard errors use the expected (Fisher) information;
# hessian = TRUE gives the observed one. Run from the repository root:
#   Rscript tests/reference_parity/_fixtures/_generate_betareg_information_R.R
suppressPackageStartupMessages({ library(betareg); library(jsonlite) })
df <- read.csv("tests/reference_parity/_fixtures/betareg_information.csv")
ctl <- function(h) betareg.control(reltol = 1e-14, maxit = 5000, hessian = h)
fits <- list(
  logit_z   = list(f = y ~ x1 + x2 | z1, link = "logit"),
  probit    = list(f = y ~ x1 + x2,      link = "probit"),
  cloglog_z = list(f = y ~ x1 + x2 | z1, link = "cloglog"),
  loglog    = list(f = y ~ x1 + x2,      link = "loglog")
)
out <- list()
for (nm in names(fits)) {
  for (h in c(FALSE, TRUE)) {
    m <- betareg(fits[[nm]]$f, data = df, link = fits[[nm]]$link,
                 link.phi = "log", control = ctl(h))
    key <- paste0(nm, if (h) "_observed" else "_expected")
    out[[key]] <- list(coef = unname(coef(m)), se = unname(sqrt(diag(vcov(m)))),
                       names = names(coef(m)), loglik = as.numeric(logLik(m)))
  }
}
out$meta <- list(R = R.version.string, betareg = as.character(packageVersion("betareg")))
writeLines(toJSON(out, digits = NA, auto_unbox = TRUE, pretty = TRUE),
           "tests/reference_parity/_fixtures/betareg_information_R.json")
