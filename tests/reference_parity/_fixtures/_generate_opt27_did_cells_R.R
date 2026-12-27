# (1) Cells of a staggered design with the reference period two before
#     treatment, and with covariates read two periods before treatment:
#     DRDID::reg_did_panel on the two outcomes and the comparison group of
#     each cell.
# (2) Conley and Taber's coefficient and placebo contrasts with a covariate:
#     fixest::feols and the residuals of the comparison states.
# (3) contdid::cont_did on doses given by the caller.
#   Rscript tests/reference_parity/_fixtures/_generate_opt27_did_cells_R.R
suppressPackageStartupMessages({library(DRDID); library(fixest); library(contdid)
                                library(jsonlite)})
setFixest_nthreads(1)
setFixest_estimation(fixef.tol = 3e-12, fixef.iter = 100000)
fx <- "tests/reference_parity/_fixtures/"
dat <- read.csv(paste0(fx, "opt27_did_panel.csv"))
dat <- dat[!is.na(dat$y), ]
unit <- dat[!duplicated(dat$id), c("id", "g")]
at <- function(v, p) dat[[v]][match(paste(unit$id, p), paste(dat$id, dat$year))]
cell <- function(g, t, base, control, x = NULL) {
  use <- (unit$g == g | control) & !is.na(at("y", t)) & !is.na(at("y", base))
  if (!is.null(x)) use <- use & !is.na(x)
  X <- if (is.null(x)) NULL else cbind(1, x[use])
  r <- reg_did_panel(at("y", t)[use], at("y", base)[use], as.integer(unit$g[use] == g),
                     covariates = X)
  data.frame(g, t, n_treated = sum(unit$g[use] == g), n = sum(use), att = r$ATT,
             se = r$se)
}
harvest <- NULL
for (g in c(2004, 2005, 2007, 2008)) for (e in c(-3, -1, 0, 1)) {
  t <- g + e; base <- g - 2
  control <- unit$g == 0 | (unit$g > max(t, base) & unit$g != g)
  harvest <- rbind(harvest, cell(g, t, base, control))
}
frozen <- NULL
for (g in c(2004, 2005, 2007, 2008)) for (t in g:2009)
  frozen <- rbind(frozen, cell(g, t, g - 1, unit$g == 0, at("x1", g - 2)))
st <- read.csv(paste0(fx, "did_few_treated_fp_panel.csv"))
st$size <- log(st$P_jt)
st <- st[order(st$state, st$year), ]
m <- feols(employed ~ DD + size | state + year, st)
path <- resid(feols(DD ~ size | state + year, st))
treated <- unique(st$state[st$DD == 1])
W <- sapply(split(resid(m), st$state),
            function(e) sum(path[st$state == treated] * e) / sum(path^2))
W <- W[names(W) != as.character(treated)]
two <- read.csv(paste0(fx, "contdid_two_period_panel.csv"))
grid <- c(0.11, 0.35, 0.62, 0.93)
cd <- cont_did(yname = "Y", tname = "time_period", idname = "id", dname = "D",
               data = two, gname = "G", target_parameter = "slope",
               aggregation = "dose", treatment_type = "continuous",
               dose_est_method = "parametric", control_group = "notyettreated",
               degree = 3, num_knots = 2, dvals = grid, bstrap = FALSE, cband = FALSE)
write(toJSON(list(harvest = harvest, frozen = frozen,
                  few = list(b = unname(coef(m)["DD"]), state = names(W), W = unname(W)),
                  dose = list(grid = grid, att_d = cd$att.d, acrt_d = cd$acrt.d)),
             digits = NA, auto_unbox = TRUE, pretty = TRUE),
      paste0(fx, "opt27_did_cells_R.json"))
