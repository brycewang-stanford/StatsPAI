# Bounds on a mean reward under the marginal sensitivity model, from three
# sources, for tests/reference_parity/test_msm_policy_bounds_parity.py.
#
# 1. bootsens::get.extrema (GPL-3, github.com/qingyuanzhao/bootsens, the code
#    of Zhao, Small and Bhattacharya): the normalised box bound of E[Y(a)].
# 2. qb() of DVDS.R (github.com/CausalML/DoublyValidDoublySharpSensitivity,
#    the replication code of Dorn, Guo and Kallus): the quantile-balancing
#    bound of E[Y(a)]. Run as a black box, with the known logging probability
#    and with in-sample quantreg::rq quantiles supplied through its hooks.
#    With K = 1 its own quantile model falls back to the marginal quantile.
# 3. For a stochastic policy over three actions neither applies, so the same
#    programs are solved with quantreg::rq and Rglpk.
#
# DVDS_R is the path of DVDS.R at the commit recorded in the output.

suppressMessages({
  library(quantreg)
  library(Rglpk)
  library(bootsens)
  library(jsonlite)
})
here <- "tests/reference_parity/_fixtures"
dvds <- Sys.getenv("DVDS_R")
stopifnot(file.exists(dvds))
qbcode <- new.env(parent = globalenv())
suppressWarnings(suppressMessages(sys.source(dvds, qbcode)))

gammas <- c(1, 1.5, 2, 4)
d <- read.csv(file.path(here, "msm_policy_bounds_binary.csv"))

known <- function(data, trainmask, testmask, form_x, form_resp, option) {
  data$e[testmask]
}
insample <- function(data, trainmask, testmask, form_x, form_resp, tau, option) {
  arm <- unique(data$Z[trainmask])
  stopifnot(length(arm) == 1)
  f <- rq(as.formula(paste(form_resp, "~", form_x)), tau = tau,
          data = data[data$Z == arm, ])
  as.numeric(predict(f, data[testmask, ]))
}
run_qb <- function(quant, K) {
  out <- suppressWarnings(qbcode$qb(
    Lambdas = gammas, data = d, form_x = "x1+x2", form_z = "Z", form_y = "Y",
    method_prop = known, option_prop = list(), method_quant = quant,
    option_quant = list(), K = K, trim = c(0, 1)))
  out[out$estimand %in% c("0", "1"), c("Lambda", "estimand", "upper", "estimate")]
}
qb_linear <- run_qb(insample, 5)
qb_const <- run_qb(qbcode$linquant, 1)

pick <- function(tab, g, arm) {
  t <- tab[tab$Lambda == g & tab$estimand == as.character(arm), ]
  c(t$estimate[!t$upper], t$estimate[t$upper])
}
binary <- list()
for (g in gammas) for (arm in 0:1) {
  A <- as.numeric(d$Z == arm)
  e <- if (arm == 1) d$e else 1 - d$e
  binary[[length(binary) + 1]] <- list(
    gamma = g, arm = arm,
    hajek = as.numeric(get.extrema(A, as.matrix(d[, c("x1", "x2")]), d$Y,
                                   gamma = log(g), fitted.prob = e,
                                   estimand = "all")),
    balanced_linear = pick(qb_linear, g, arm),
    balanced_constant = pick(qb_const, g, arm))
}

# --- three actions, stochastic target: the programs themselves -------------
m <- read.csv(file.path(here, "msm_policy_bounds_multi.csv"))
n <- nrow(m)
solve_upper <- function(r, g, x) {
  lo <- 1 + (1 - m$e) / (g * m$e)
  hi <- 1 + g * (1 - m$e) / m$e
  rows <- list()
  rhs <- c()
  for (a in sort(unique(m$a))) {
    s <- m$a == a
    q <- rep(0, n)
    f <- if (x) r[s] ~ m$x1[s] + m$x2[s] else r[s] ~ 1
    q[s] <- fitted(rq(f, tau = g / (1 + g)))
    for (h in list(rep(1, n), q)) {
      rows[[length(rows) + 1]] <- ifelse(s, m$pi * h, 0)
      rhs <- c(rhs, sum(rows[[length(rows)]] / m$e))
    }
  }
  # w = lo + t, 0 <= t <= hi - lo
  M <- do.call(rbind, rows)
  sol <- Rglpk_solve_LP(m$pi * r, M, rep("==", nrow(M)), rhs - M %*% lo,
                        bounds = list(upper = list(ind = 1:n, val = hi - lo)),
                        max = TRUE, control = list(canonicalize_status = TRUE))
  stopifnot(sol$status == 0)
  (sol$optimum + sum(m$pi * r * lo)) / sum(m$pi / m$e)
}
hajek_upper <- function(r, g) {
  # Charnes-Cooper: y = s w with sum(pi y) = 1, lo s <= y <= hi s
  lo <- 1 + (1 - m$e) / (g * m$e)
  hi <- 1 + g * (1 - m$e) / m$e
  M <- rbind(cbind(diag(n), -hi), cbind(-diag(n), lo), c(m$pi, 0))
  lift <- min(r) # GLPK variables are nonnegative, the objective need not be
  sol <- Rglpk_solve_LP(c(m$pi * (r - lift), 0), M,
                        c(rep("<=", 2 * n), "=="), c(rep(0, 2 * n), 1), max = TRUE)
  stopifnot(sol$status == 0)
  sol$optimum + lift
}
multi <- list()
for (g in gammas[-1]) {
  multi[[length(multi) + 1]] <- list(
    gamma = g,
    hajek = c(-hajek_upper(-m$r, g), hajek_upper(m$r, g)),
    balanced_linear = c(-solve_upper(-m$r, g, TRUE), solve_upper(m$r, g, TRUE)),
    balanced_constant = c(-solve_upper(-m$r, g, FALSE), solve_upper(m$r, g, FALSE)))
}

write_json(
  list(binary = binary, multi = multi,
       versions = list(
         R = R.version.string,
         bootsens = as.character(packageVersion("bootsens")),
         bootsens_commit = "6008a8d895fd8e5778bce24639d03fdfc492c66e",
         DVDS_commit = "26cbbf6e90dcd0648c837c0d58568375291dd522",
         DVDS_md5 = unname(tools::md5sum(dvds)),
         quantreg = as.character(packageVersion("quantreg")),
         Rglpk = as.character(packageVersion("Rglpk")))),
  file.path(here, "msm_policy_bounds_R.json"),
  auto_unbox = TRUE, digits = NA, pretty = TRUE)
