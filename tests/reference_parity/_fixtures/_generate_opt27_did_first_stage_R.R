# First stages of rank below their number of columns (2026-12-28): unit effects
# next to state x year effects. did2s 1.2.1 on fixest, fixef.tol = 3e-12.
#   Rscript tests/reference_parity/_fixtures/_generate_opt27_did_first_stage_R.R
# Writes both panels and the results. The Stata side is
# _generate_opt27_did_first_stage_Stata.do, to be run afterwards.
suppressPackageStartupMessages({ library(did2s); library(fixest); library(jsonlite) })
setFixest_nthreads(1); setFixest_notes(FALSE)
setFixest_estimation(fixef.tol = 3e-12, fixef.iter = 100000)
fx <- "tests/reference_parity/_fixtures"

# (1) an unbalanced panel, 14 states, six columns of weights
set.seed(777)
n <- 110
u <- data.frame(id = sort(sample(1:5000, n)),
                g = sample(c(0, 2005, 2006, 2008, 2010), n, TRUE, c(.25, .25, .2, .2, .1)),
                state = sample(1:14, n, TRUE), a = rnorm(n), z = round(rnorm(n), 2))
d <- merge(u, data.frame(year = 2002:2011))
d <- d[order(d$id, d$year), ]
N <- nrow(d)
d$d <- as.integer(d$g > 0 & d$year >= d$g)
d$x1 <- round(0.4 * d$a + rnorm(N), 1)
# never varies within a unit before treatment
d$late <- d$d * d$z
for (k in 1:6) d[[paste0("w", k)]] <- round(runif(N, 0.2, 3), 3)
d$y <- round(d$a + 0.2 * (d$year - 2002) * (1 + 0.4 * d$z) + 0.3 * d$x1 +
               d$d * (0.5 + 0.1 * (d$year - d$g)) + rnorm(N), 1)
d <- d[runif(N) > 0.12, ]
write.csv(d[, c("id", "year", "g", "d", "state", "x1", "late", paste0("w", 1:6), "y")],
          file.path(fx, "opt27_did_first_stage_panel.csv"), row.names = FALSE)
fit <- function(data, first, ...) {
  m <- did2s(data, yname = "y", treatment = "d", first_stage = first,
             second_stage = ~i(d, ref = 0), verbose = FALSE, ...)
  list(b = unname(coef(m)), se = unname(se(m)), n = nobs(m))
}
out <- list()
for (k in 1:6) out[[paste0("w", k)]] <-
  fit(d, ~0 + x1 | id + state^year, cluster_var = "state", weights = paste0("w", k))
out$unweighted <- fit(d, ~0 + x1 | id + state^year, cluster_var = "id")
out$late <- fit(d, ~0 + late + x1 | id + state^year, cluster_var = "state", weights = "w1")

# (2) markets; in market 1 the never treated enter in year 3, when the only
# other units are already treated: no untreated row links the two groups
p <- expand.grid(year = 1:7, id = 0:59)
p$m <- p$id %% 4
p$g <- c(0, 3, 5)[p$id %% 3 + 1]
p <- p[!(p$m == 1 & ((p$g == 0 & p$year < 3) | p$g == 5)), ]
p$d <- as.integer(p$g > 0 & p$year >= p$g)
p$y <- round(rnorm(60)[p$id + 1] + 0.3 * p$year + p$d + rnorm(nrow(p)), 2)
write.csv(p[, c("id", "year", "m", "g", "d", "y")],
          file.path(fx, "opt27_did_unlinked_panel.csv"), row.names = FALSE)
# The rows of market 1 out by hand; with them did2s takes whatever level
# fixest happens to give the second group ("The fixed-effects are not regular").
out$unlinked_removed <- fit(p[!(p$m == 1 & p$d == 1), ], ~0 | id + m^year, cluster_var = "id")
out$unlinked_kept <- fit(p, ~0 | id + m^year, cluster_var = "id")
out$versions <- list(did2s = as.character(packageVersion("did2s")),
                     fixest = as.character(packageVersion("fixest")), R = R.version.string)
write_json(out, file.path(fx, "opt27_did_first_stage_R.json"), digits = NA,
           auto_unbox = TRUE, pretty = TRUE)
