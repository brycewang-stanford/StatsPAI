# Honore's fixed-effects tobit in R: plm::pldv(model = "fd") on a simulated
# panel written here. Run from this folder:
#   Rscript _generate_xttobit_fe_R.R        (plm 2.6.7)
suppressMessages({library(plm); library(jsonlite)})
set.seed(11)
N <- 120; T <- 5
id <- rep(1:N, each = T); t <- rep(1:T, N)
a <- rnorm(N)[id]
x1 <- 0.6 * a + rnorm(N * T); x2 <- rnorm(N * T)
y <- pmax(a + x1 - 0.7 * x2 + rnorm(N * T), 0)
d <- data.frame(id, t, x1 = round(x1, 6), x2 = round(x2, 6), y = round(y, 6))
write.csv(d, "xttobit_fe_data.csv", row.names = FALSE)
# The default Newton search of pldv stops early on this panel (the score of
# its objective is -0.31 at the reported coefficients); BFGS finds the root.
pack <- function(data, sample) {
  m <- pldv(y ~ x1 + x2, pdata.frame(data, index = c("id", "t")),
            model = "fd", objfun = "lsq", sample = sample, method = "bfgs")
  list(coef = unname(coef(m)), se = unname(sqrt(diag(vcov(m)))))
}
out <- list(plm = as.character(packageVersion("plm")),
            cens = pack(d, "cens"), trunc = pack(d[d$y > 0, ], "trunc"))
write_json(out, "xttobit_fe_R.json", digits = 14, auto_unbox = TRUE, pretty = TRUE)
