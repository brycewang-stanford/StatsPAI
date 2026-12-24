# MASS::glm.nb standard errors, plain and prior-weighted, and
# sandwich::vcovHC on both, for sp.nbreg(information = "expected").
# Data: tests/r_parity/data/42_nbreg.csv, weights 1 + (row %% 4).
# Rscript tests/reference_parity/_fixtures/_generate_nbreg_information_R.R
suppressPackageStartupMessages({library(MASS); library(sandwich); library(jsonlite)})
d <- read.csv("tests/r_parity/data/42_nbreg.csv")
d$w <- 1 + (seq_len(nrow(d)) %% 4)
ctl <- glm.control(epsilon = 1e-14, maxit = 500)
out <- list()
for (k in c("none", "w")) {
  f <- if (k == "none") glm.nb(y ~ x1 + x2, data = d, control = ctl) else
    glm.nb(y ~ x1 + x2, data = d, weights = w, control = ctl)
  out[[k]] <- list(coef = unname(coef(f)), theta = f$theta,
    se = unname(sqrt(diag(vcov(f)))),
    HC0 = unname(sqrt(diag(vcovHC(f, type = "HC0")))),
    HC1 = unname(sqrt(diag(vcovHC(f, type = "HC1")))))
}
out$versions <- list(MASS = as.character(packageVersion("MASS")),
                     sandwich = as.character(packageVersion("sandwich")))
write_json(out, "tests/reference_parity/_fixtures/nbreg_information_R.json", digits = NA, auto_unbox = TRUE)
