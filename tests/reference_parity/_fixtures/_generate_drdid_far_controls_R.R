# R DRDID on a two-period panel where most comparison units have a propensity
# score far below 1e-6. Reference for the lower end of the score, which DRDID
# leaves alone.
#   Rscript tests/reference_parity/_fixtures/_generate_drdid_far_controls_R.R
suppressPackageStartupMessages({library(DRDID); library(jsonlite)})
dir <- "tests/reference_parity/_fixtures"
set.seed(20261224)
n <- 1500
x1 <- c(rnorm(150, 5, 1), rnorm(150, 6.3, 1), rnorm(n - 300, 15, 3))
x2 <- rnorm(n)
d <- c(rep(1, 150), rep(0, n - 150))
y0 <- x1 + x2 + rnorm(n)
y1 <- y0 + 0.4 * x1 + 0.02 * x1^2 + 0.5 * d + rnorm(n)
panel <- data.frame(id = 1:n, d = d, x1 = round(x1, 6), x2 = round(x2, 6),
                    y0 = round(y0, 6), y1 = round(y1, 6))
write.csv(panel, file.path(dir, "drdid_far_controls.csv"), row.names = FALSE)
panel <- read.csv(file.path(dir, "drdid_far_controls.csv"))
X <- cbind(1, panel$x1, panel$x2)
run <- function(f) { r <- f(panel$y1, panel$y0, panel$d, X); list(att = r$ATT, se = r$se) }
p <- glm(d ~ x1 + x2, binomial, panel)$fitted.values
out <- list(version = as.character(packageVersion("DRDID")),
            share_below = mean(p[panel$d == 0] < 1e-6),
            dr = run(drdid_panel), dr_imp = run(drdid_imp_panel),
            ipw = run(std_ipw_did_panel), ipw_abadie = run(ipw_did_panel))
write_json(out, file.path(dir, "drdid_far_controls_R.json"), auto_unbox = TRUE, digits = NA, pretty = TRUE)
