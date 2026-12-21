# Causal decomposition of a disparity, R causal.decomp (Kang, Park) as
# reference of sp.disparity_decompose (2026-12-22).
#
# Reads dec22_disparity.csv (written by _generate_dec22_disparity_data.py)
# and writes dec22_disparity_R.json.
#
# Two specifications, both with a continuous mediator and outcome and the
# covariates centred at their sample means (as the package documents for
# conditional = TRUE):
#   A  fit.m: m ~ g + c1 + c2       fit.y: y ~ g + m + m:g + c1 + c2
#   B  fit.m: m ~ g + c1 + c2       fit.y: y ~ g + s + m + m:g + c1 + c2
#      (s an intermediate confounder)
#
# 1. pocr(): deterministic point estimates (initial disparity, remaining,
#    reduction) -> T2 at 1e-9 (sims = 2; the bootstrap does not touch the
#    point estimate).
# 2. smi(conditional = TRUE): its point estimate uses one random draw of
#    the mediator per unit, so it is compared by seed replication (T3).
#    Design, fixed here before the first run on this dataset:
#      - K = 2000 seeds per side, seed_k = 1000 + 100000 k, k = 0..K-1
#        (smi(seed = seed_k) here; numpy default_rng(seed_k) in
#        _generate_dec22_disparity_seed_py.py);
#      - quantity: disparity remaining (reduction = initial - remaining,
#        and the initial disparity is deterministic, compared at 1e-9);
#      - sampling SE: SD of the remaining disparity over causal.decomp's
#        own nonparametric bootstrap, smi(sims = 1000, seed = 20261222);
#      - equivalence of the seed means: TOST at 5% (normal critical value;
#        the test repeats it with Welch t) with margin
#        delta = 0.1 x sampling SE;
#      - the ratio of the two seed-to-seed SDs within [0.9, 1/0.9].
#    A failure is reported as a failure; a rerun would need fresh seeds.
#
# causal.decomp 0.2.0 (CRAN, GPL-2) lives in a private library and is run
# as a black box:
#   R_LIBS=~/.statspai-rlib-pc-nonpar1 Rscript _generate_dec22_disparity_R.R
# (jsonlite from the user library.)

suppressMessages({
  library(jsonlite)
  library(causal.decomp)
})

T3_K <- 2000L
T3_SEEDS <- 1000 + 100000 * (0:(T3_K - 1L))
T3_DELTA_SAMPLING_SE <- 0.1
T3_SD_RATIO <- c(0.9, 1 / 0.9)
BOOT_SIMS <- 1000L
BOOT_SEED <- 20261222L

args <- commandArgs(trailingOnly = FALSE)
here <- dirname(sub("^--file=", "", args[grep("^--file=", args)]))
if (length(here) == 0) here <- "."
d <- read.csv(file.path(here, "dec22_disparity.csv"))
d$g <- factor(d$g, levels = c(0, 1))
d$c1 <- d$c1 - mean(d$c1)
d$c2 <- d$c2 - mean(d$c2)

fit.m <- lm(m ~ g + c1 + c2, data = d)
fits.y <- list(
  A = lm(y ~ g + m + m:g + c1 + c2, data = d),
  B = lm(y ~ g + s + m + m:g + c1 + c2, data = d)
)
cov <- c("c1", "c2")
row_names <- c("initial", "remaining", "reduction")

point <- function(res) setNames(as.list(res$result[, 1]), row_names)

out <- list(
  meta = list(
    R = R.version.string,
    causal.decomp = as.character(packageVersion("causal.decomp")),
    specs = list(
      A = deparse(formula(fits.y$A)),
      B = deparse(formula(fits.y$B)),
      mediator = deparse(formula(fit.m))
    ),
    t3 = list(
      K = T3_K, seeds = "1000 + 100000 k, k = 0..K-1",
      delta_sampling_se = T3_DELTA_SAMPLING_SE,
      sd_ratio_bounds = T3_SD_RATIO,
      boot_sims = BOOT_SIMS, boot_seed = BOOT_SEED
    )
  )
)

for (spec in names(fits.y)) {
  fy <- fits.y[[spec]]
  pc <- suppressMessages(pocr(fit.m = fit.m, fit.y = fy, sims = 2,
                              covariates = cov, group = "g", seed = 1))
  boot <- suppressMessages(smi(fit.m = fit.m, fit.y = fy, sims = BOOT_SIMS,
                               conditional = TRUE, covariates = cov,
                               group = "g", seed = BOOT_SEED))
  seeds <- vapply(T3_SEEDS, function(s) {
    r <- suppressMessages(smi(fit.m = fit.m, fit.y = fy, sims = 2,
                              conditional = TRUE, covariates = cov,
                              group = "g", seed = s))
    r$result[2, 1]
  }, numeric(1))
  out[[spec]] <- list(
    pocr = point(pc),
    smi_initial = boot$result[1, 1],
    smi_boot_point = point(boot),
    smi_sampling_se = sd(boot$all.result[2, ]),
    smi_remaining_by_seed = seeds
  )
}

writeLines(
  toJSON(out, digits = NA, auto_unbox = TRUE, pretty = TRUE),
  file.path(here, "dec22_disparity_R.json")
)
