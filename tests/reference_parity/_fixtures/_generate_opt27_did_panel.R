# The panel of the option comparisons of 2026-12-27 for difference-in-differences.
# Made to hurt: unit ids that are neither consecutive nor sorted by cohort, holes,
# missing outcomes and covariates, ties, 17 clusters of unequal size, weights that
# vary within a unit (wt) and that do not (w).
#   Rscript tests/reference_parity/_fixtures/_generate_opt27_did_panel.R
fx <- "tests/reference_parity/_fixtures"
set.seed(20261227)
n <- 160
u <- data.frame(id = sort(sample(1000:9999, n)),
                g = sample(c(0, 2004, 2005, 2007, 2008), n, TRUE,
                           c(.3, .15, .2, .2, .15)),
                state = sample(1:17, n, TRUE, (1:17)^0.7),
                region = sample(1:3, n, TRUE), a = rnorm(n),
                xc = round(rnorm(n), 3), w = round(rexp(n) + 0.2, 3))
d <- merge(u, data.frame(year = 2001:2009))
d <- d[order(d$id, d$year), ]
N <- nrow(d)
d$d <- as.integer(d$g > 0 & d$year >= d$g)
d$x1 <- round(0.5 * d$a + 0.05 * (d$year - 2001) + rnorm(N), 3)
d$wt <- round(d$w * runif(N, 0.5, 1.5), 3)
d$rel <- ifelse(d$g > 0, d$year - d$g, -99)
d$y <- round(d$a + 0.15 * (d$year - 2001) * (1 + 0.3 * d$xc) + 0.4 * d$x1 +
               d$d * (0.4 + 0.15 * d$rel + 0.2 * d$region) + rnorm(N, sd = 0.7), 2)
d <- d[runif(N) > 0.06, ]
d$y[sample(nrow(d), 12)] <- NA
d$x1[sample(nrow(d), 15)] <- NA
write.csv(d[sample(nrow(d)), c("id", "year", "g", "d", "rel", "state", "region", "xc", "x1",
                "w", "wt", "y")],
          file.path(fx, "opt27_did_panel.csv"), row.names = FALSE, na = "")
