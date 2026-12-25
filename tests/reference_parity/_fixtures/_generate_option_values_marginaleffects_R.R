# Every value of variables=, comparison=, type=, wts=, by=, hypothesis=,
# equivalence= and vcov = FALSE of marginaleffects' six functions, on a linear,
# a logit and a Poisson fit (2026-12-25). R marginaleffects is a black box.
# Data: marginaleffects_data.csv. Run: Rscript <this file>
suppressPackageStartupMessages({library(marginaleffects); library(jsonlite)})
f <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
here <- dirname(normalizePath(f))
d <- read.csv(file.path(here, "marginaleffects_data.csv"))
d$g <- factor(d$g)
nd <- d[c(3, 40, 77, 120, 9, 81), ]
tight <- glm.control(epsilon = 1e-14, maxit = 100)
models <- list(
  lm = lm(yc ~ x + I(x^2) + b + g, data = d),
  logit = glm(y ~ x * b + z + g, data = d, family = binomial(), control = tight),
  poisson = glm(cnt ~ x + z + g, data = d, family = poisson(), control = tight))
out <- list(version = as.character(packageVersion("marginaleffects")),
            R = R.version.string, cases = list())
STAT <- c("estimate", "std.error", "p.value", "conf.low", "conf.high",
          "p.value.noninf", "p.value.nonsup", "p.value.equiv")
# A slope is a central difference over eps there: two steps, extrapolated in the
# test to the derivative.
slope <- function(m, fun, args, r_args) for (e in c(1e-2, 5e-3))
  put(m, fun, c(args, list(eps = e)), c(r_args, list(eps = e)))
put <- function(m, fun, args, r_args) {
  # unit-level tables on a few rows: one Jacobian per row is slow
  if (!startsWith(fun, "avg_") && is.null(r_args$newdata)) {
    args$newdata <- TRUE; r_args$newdata <- nd
  }
  tab <- tryCatch(as.data.frame(do.call(getExportedValue("marginaleffects", fun),
    c(list(models[[m]]), r_args, list(numderiv = "richardson")))),
    error = function(e) { message(m, " ", fun, " ", toJSON(args, auto_unbox = TRUE), ": ",
                                  conditionMessage(e)); NULL })
  if (is.null(tab)) return(invisible())
  keep <- intersect(c("term", "contrast", "hypothesis", "g", STAT), names(tab))
  tab <- tab[seq_len(min(nrow(tab), 12)), keep, drop = FALSE]
  for (k in intersect(c("term", "contrast", "hypothesis", "g"), keep)) tab[[k]] <- as.character(tab[[k]])
  out$cases[[length(out$cases) + 1]] <<- list(model = m, fun = fun, args = args, table = tab)
}
one <- function(v, x) setNames(list(x), v)
for (m in names(models)) {
  link <- m != "lm"
  for (fun in c("avg_comparisons", "comparisons")) {
    changes <- list(c("x", "sd"), c("x", "2sd"), c("x", "iqr"), c("x", "minmax"),
                    c("g", "reference"), c("g", "sequential"), c("g", "pairwise"), c("g", "minmax"),
                    c("g", "revreference"), c("g", "revsequential"), c("g", "revpairwise"))
    ratios <- c("difference", "ratio", "lnratio", "lift", if (m == "logit") "lnor")
    if (m == "lm") ratios <- c("difference", "ratio", "lift")
    for (ch in changes) for (cmp in setdiff(ratios, if (ch[1] == "g") "lift"))
      put(m, fun, list(change = ch, comparison = cmp),
          list(variables = one(ch[1], ch[2]), comparison = cmp))
    # the average of expdydx divides by the step without a difference in
    # marginaleffects 0.32.0 (it doubles when eps is halved): per row only
    for (cmp in c("dydx", "eyex", "eydx", "dyex", "expdydx")) for (s in c("", "avg"))
      if (cmp != "expdydx" || (fun == "comparisons" && s == ""))
        slope(m, fun, list(change = "x", comparison = paste0(cmp, s)),
              list(variables = "x", comparison = paste0(cmp, s)))
    # "...avgwts" is sp's name for the weighted form, which R now spells with wts =
    for (cmp in setdiff(ratios, "lift")) for (s in c("avg", "avgwts"))
      put(m, fun, list(change = "g", comparison = paste0(cmp, s), wts = if (s == "avgwts") "w"),
          c(list(variables = "g", comparison = paste0(cmp, "avg")), if (s == "avgwts") list(wts = "w")))
    # lift pools the contrasts of a factor into one row there (they share the
    # label 'liftavg'), so one pair of levels at a time
    for (p in list(c(0, 1), c(1, 2), c(2, 0))) for (s in c("", "avg", "avgwts"))
      put(m, fun, list(pair = p, comparison = paste0("lift", s), wts = if (s == "avgwts") "w"),
          c(list(variables = list(g = as.character(p)), comparison = if (s == "") "lift" else "liftavg"),
            if (s == "avgwts") list(wts = "w")))
    if (link) for (ch in changes)
      put(m, fun, list(change = ch, type = "link"), list(variables = one(ch[1], ch[2]), type = "link"))
    put(m, fun, list(change = "g", by = "g", wts = "w"), list(variables = "g", by = "g", wts = "w"))
    put(m, fun, list(change = "g", vcov = FALSE), list(variables = "g", vcov = FALSE))
    put(m, fun, list(change = "g", hypothesis = "b2 = b1", newdata = TRUE),
        list(variables = "g", hypothesis = "b2 = b1", newdata = nd))
    put(m, fun, list(change = "g", equivalence = c(-.1, .2), newdata = TRUE),
        list(variables = "g", equivalence = c(-.1, .2), newdata = nd))
  }
  for (fun in c("avg_slopes", "slopes")) {
    for (s in c("dydx", "eyex", "eydx", "dyex")) for (v in list("x", "g"))
      slope(m, fun, list(change = v, slope = s, newdata = TRUE), list(variables = v, slope = s, newdata = nd))
    if (link) slope(m, fun, list(change = "x", type = "link"), list(variables = "x", type = "link"))
    slope(m, fun, list(change = "x", by = "g", wts = "w"), list(variables = "x", by = "g", wts = "w"))
    slope(m, fun, list(change = "x", vcov = FALSE), list(variables = "x", vcov = FALSE))
    put(m, fun, list(change = "g", hypothesis = "b2 = b1", newdata = TRUE),
        list(variables = "g", hypothesis = "b2 = b1", newdata = nd))
    slope(m, fun, list(change = "x", equivalence = c(-.1, .2), newdata = TRUE),
        list(variables = "x", equivalence = c(-.1, .2), newdata = nd))
  }
  for (fun in c("avg_predictions", "predictions")) {
    ty <- if (link) c("response", "link") else "response"
    for (t in ty) {
      put(m, fun, list(type = t), list(type = t))
      put(m, fun, list(type = t, by = "g", wts = "w"), list(type = t, by = "g", wts = "w"))
      put(m, fun, list(type = t, vcov = FALSE), list(type = t, vcov = FALSE))
      put(m, fun, list(type = t, equivalence = c(0, 1), newdata = TRUE),
          list(type = t, equivalence = c(0, 1), newdata = nd))
      put(m, fun, list(type = t, hypothesis = "b3 = b1", newdata = TRUE, by = "g"),
          list(type = t, hypothesis = "b3 = b1", newdata = nd, by = "g"))
      if (fun == "avg_predictions") for (w in list(NULL, "w"))
        put(m, fun, list(type = t, variables = "g", wts = w), c(list(type = t, variables = "g"), if (!is.null(w)) list(wts = w)))
    }
  }
}
write(toJSON(out, digits = 17, auto_unbox = TRUE, dataframe = "rows", na = "null", null = "null"),
      file.path(here, "option_values_marginaleffects_R.json"))
cat(length(out$cases), "cases\n")
