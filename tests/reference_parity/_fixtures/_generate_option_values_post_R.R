# datagrid(FUN = , FUN_<type> = )
# (test_option_values_post_Stata_parity.py).
#   cd tests/reference_parity/_fixtures; Rscript _generate_option_values_post_R.R
suppressPackageStartupMessages({library(marginaleffects); library(jsonlite)})
g <- data.frame(num = c(1.5, 2.5, 3.5, 10, 11, 12.25), dbl = c(3.5, 4, 4, 5, 5, 9),
                lgl = c(TRUE, FALSE, TRUE, TRUE, FALSE, FALSE),
                fac = factor(c("z", "y", "z", "y", "y", "x"), levels = c("z", "y", "x")),
                day = as.Date("2020-01-01") + c(4, 0, 1, 1, 9, 30))
n <- g[, c("num", "dbl")]
grid <- function(...) { r <- as.data.frame(datagrid(...)); r$rowid <- NULL
  if ("day" %in% names(r)) r$day <- as.character(r$day); r }
threenum <- function(x) mean(x) + c(-1, 0, 1) * sd(x)
out <- list(versions = list(marginaleffects = as.character(packageVersion("marginaleffects"))))
for (f in c("mean", "median", "min", "max", "range", "unique", "fivenum", "threenum"))
  out$fun[[f]] <- grid(newdata = n, FUN = match.fun(f))
out$types <- list(factor = grid(newdata = g, FUN_factor = unique),
                  logical = grid(newdata = g, FUN_logical = unique),
                  other = grid(newdata = g, FUN_other = min))
write_json(out, "option_values_post_R.json", digits = NA, auto_unbox = TRUE, dataframe = "columns")
