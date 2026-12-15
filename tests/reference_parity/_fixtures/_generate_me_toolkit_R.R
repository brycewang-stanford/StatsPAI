# Reference values for test_me_toolkit_parity.py: formula hypotheses,
# equivalence tests, comparison names, cross-contrasts, data grids and
# conformal prediction. R marginaleffects (GPL-3) is a black box here: only
# its output is read. Data: marginaleffects_data.csv.
suppressPackageStartupMessages({
  library(marginaleffects)
  library(nnet)
  library(jsonlite)
})
args <- commandArgs(trailingOnly = FALSE)
here <- dirname(normalizePath(sub("--file=", "", args[grep("--file=", args)])))
d <- read.csv(file.path(here, "marginaleffects_data.csv"))
d$g <- factor(d$g)
RICH <- "richardson" # exact enough a Jacobian to compare standard errors at 1e-7

grab <- function(tab) {
  tab <- as.data.frame(tab)
  drop <- c("s.value", "df", "predicted_lo", "predicted_hi", "predicted", "x", "z",
            "w", "y", "yc", "cnt")
  out <- tab[, setdiff(names(tab), drop), drop = FALSE]
  for (k in names(out)) if (!is.numeric(out[[k]])) out[[k]] <- as.character(out[[k]])
  out
}
tight <- glm.control(epsilon = 1e-14, maxit = 100)
m <- glm(y ~ x * b + z + g, data = d, family = binomial(), control = tight)
p <- glm(cnt ~ x + z + g, data = d, family = poisson(), control = tight)
out <- list(versions = list(
  marginaleffects = as.character(packageVersion("marginaleffects")),
  nnet = as.character(packageVersion("nnet")), R = R.version.string
))

rhs <- c("pairwise", "revpairwise", "reference", "revreference", "sequential",
         "meandev", "meanotherdev", "trt_vs_ctrl")
hyp <- list()
for (r in rhs) for (l in c("difference", "ratio")) {
  f <- as.formula(paste(l, "~", r))
  hyp[[paste(l, "~", r)]] <- grab(avg_predictions(m, by = "g", hypothesis = f, numderiv = RICH))
  if (r %in% c("reference", "sequential")) {
    f <- as.formula(paste(l, "~", r, "| b"))
    hyp[[paste(l, "~", r, "| b")]] <- grab(
      avg_predictions(m, by = c("g", "b"), hypothesis = f, numderiv = RICH))
  }
}
for (r in c("poly", "helmert")) hyp[[paste("~", r)]] <- grab(
  avg_predictions(m, by = "g", hypothesis = as.formula(paste("~", r)), numderiv = RICH))
hyp[["grid"]] <- grab(predictions(m, type = "response", numderiv = RICH,
  newdata = datagrid(x = c(0, 1), b = c(0, 1)), hypothesis = ~reference))
hyp[["term"]] <- grab(avg_comparisons(m, variables = c("b", "x"), by = "g",
  hypothesis = ~ pairwise | term, numderiv = RICH))
hyp[["null"]] <- grab(avg_predictions(m, hypothesis = 0.5, numderiv = RICH))
hyp[["matrix"]] <- grab(avg_predictions(m, by = "g", numderiv = RICH,
  hypothesis = cbind(first = c(1, -1, 0), second = c(1, 1, -2))))
out$hypothesis <- hyp

out$equivalence <- list(
  predictions = grab(avg_predictions(m, by = "g", equivalence = c(0.55, 0.7), numderiv = RICH)),
  difference = grab(avg_predictions(m, by = "g", hypothesis = difference ~ reference,
    equivalence = c(-0.1, 0.1), numderiv = RICH)),
  ratio_t = grab(avg_predictions(m, by = "g", hypothesis = ratio ~ reference,
    equivalence = c(0.8, 1.25), df = 30, numderiv = RICH)),
  slope = grab(hypotheses(avg_slopes(m, variables = "x", numderiv = RICH),
    equivalence = c(0.1, 0.25))),
  coefficients = grab(hypotheses(m, equivalence = c(-0.5, 0.5)))
)

cmp <- list()
slopes_at <- list()
eps <- 1e-5 # the slopes are difference quotients over eps
for (c0 in c("difference", "ratio", "lnratio", "lnor", "lift")) {
  for (nm in c("logit", "poisson")) {
    if (c0 == "lnor" && nm == "poisson") next
    fit <- if (nm == "logit") m else p
    cmp[[paste(nm, c0, "unit")]] <- head(grab(
      comparisons(fit, variables = "x", comparison = c0, numderiv = RICH)), 5)
    cmp[[paste(nm, c0, "avg")]] <- grab(
      avg_comparisons(fit, variables = c("x", "g"), comparison = c0, numderiv = RICH))
    cmp[[paste(nm, paste0(c0, "avg"), "unit call")]] <- grab(
      comparisons(fit, variables = "x", comparison = paste0(c0, "avg"), numderiv = RICH))
    cmp[[paste(nm, c0, "by")]] <- grab(
      avg_comparisons(fit, variables = "x", comparison = c0, by = "g", wts = "w", numderiv = RICH))
  }
}
for (c0 in c("dydx", "eyex", "eydx", "dyex", "expdydx")) {
  # two step sizes: the test extrapolates them to the derivative
  steps <- lapply(c(1e-2, 5e-3), function(e) {
    tab <- as.data.frame(comparisons(m, variables = "x", comparison = c0, eps = e,
      numderiv = RICH))
    head(tab[, c("estimate", "std.error")], 5)
  })
  names(steps) <- c("h", "h2")
  slopes_at[[c0]] <- steps
  if (c0 != "expdydx") cmp[[paste("logit", c0, "avg")]] <- grab(
    avg_comparisons(m, variables = c("x", "b"), comparison = c0, eps = eps, numderiv = RICH))
}
cmp[["custom"]] <- grab(avg_comparisons(m, variables = "b", by = "g", numderiv = RICH,
  comparison = function(hi, lo) mean(hi) / (1 - mean(lo))))
out$comparison <- cmp
out$slopes_at <- slopes_at

out$cross <- list(
  factors = grab(avg_comparisons(m, variables = c("b", "g"), cross = TRUE, numderiv = RICH)),
  ratio = grab(avg_comparisons(m, variables = list(x = 2, g = "pairwise"), cross = TRUE,
    comparison = "ratio", numderiv = RICH)),
  by = grab(avg_comparisons(m, variables = list(x = 2, b = c(0, 1)), cross = TRUE, by = "g",
    numderiv = RICH)),
  lift_weighted = grab(avg_comparisons(m, variables = c("b", "g"), cross = TRUE,
    comparison = "lift", wts = "w", numderiv = RICH)),
  unit = head(data.frame(comparisons(m, variables = c("x", "b"), cross = TRUE,
    numderiv = RICH))[, c("estimate", "std.error")], 5)
)

# -- data grids
grid <- data.frame(
  num = c(1.5, 2.5, 3.5, 10, 11, 12.25), int = c(1L, 2L, 2L, 7L, 9L, 9L),
  bin = c(0, 1, 1, 0, 1, 0), bin1 = c(0, 1, 1, 1, 1, 0),
  chr = c("b", "a", "b", "a", "c", "c"), lgl = c(TRUE, FALSE, TRUE, TRUE, FALSE, FALSE),
  grp = c("u", "u", "u", "v", "v", "v"), dbl = c(3, 4, 4, 5, 5, 9)
)
grid$fac <- factor(c("z", "y", "z", "y", "y", "x"), levels = c("z", "y", "x"))
out$datagrid <- list(
  default = as.data.frame(datagrid(newdata = grid)),
  values = as.data.frame(datagrid(newdata = grid, num = range, chr = unique)),
  balanced = as.data.frame(datagrid(newdata = grid, grid_type = "balanced")),
  counterfactual = as.data.frame(datagrid(newdata = grid, num = c(1, 2), bin = c(0, 1),
    grid_type = "counterfactual")),
  dataframe = as.data.frame(datagrid(newdata = grid, num = c(1, 2), bin = c(0, 1),
    grid_type = "dataframe")),
  by = as.data.frame(datagrid(newdata = grid, by = "grp")),
  by_values = as.data.frame(datagrid(newdata = grid, by = "grp", num = mean, chr = c("a", "c"))),
  fun = as.data.frame(datagrid(newdata = grid, FUN_numeric = median, FUN_character = unique)),
  fun_integer = as.data.frame(datagrid(newdata = grid, FUN_integer = max, FUN_binary = mean)),
  fivenum = as.data.frame(datagrid(newdata = d, x = fivenum, b = c(0, 1))),
  predictions = grab(predictions(m, type = "response", numderiv = RICH,
    newdata = datagrid(x = c(0, 1), g = unique)))
)

# -- conformal prediction
tr <- d[1:200, ]; ca <- d[201:340, ]; te <- d[341:400, ]
lin <- lm(yc ~ x + b, data = tr)
split <- as.data.frame(inferences(predictions(lin, newdata = te, conf_level = 0.9),
  method = "conformal_split", data_calib = ca))
tiny <- lm(yc ~ x + b, data = d[1:20, ])
# one observation per fold: no randomness left, so CV+ is comparable
cvp <- as.data.frame(inferences(predictions(tiny, newdata = te, conf_level = 0.8),
  method = "conformal_cv+", R = 20))
mm <- multinom(g ~ x + z + cnt, data = tr, trace = FALSE, reltol = 1e-15, maxit = 1000)
soft <- as.data.frame(inferences(predictions(mm, newdata = te, conf_level = 0.8),
  method = "conformal_split", data_calib = ca, conformal_score = "softmax"))
out$conformal <- list(
  split = split[, c("estimate", "pred.low", "pred.high")],
  cv_plus = cvp[, c("estimate", "pred.low", "pred.high")],
  softmax = vapply(soft$pred.set, function(s) paste(levels(d$g)[as.integer(s)], collapse = " "), "")
)
writeLines(toJSON(out, digits = NA, auto_unbox = TRUE, dataframe = "columns", na = "null"),
           file.path(here, "me_toolkit_R.json"))
