# Association rules of arules::apriori.
# Run from this directory: Rscript _generate_rules_R.R
suppressPackageStartupMessages({library(arules); library(jsonlite)})
set.seed(11)
n <- 300; items <- letters[1:12]
taste <- matrix(rbeta(3 * 12, 0.5, 1), 3)
kind <- sample(3, n, TRUE)
X <- matrix(runif(n * 12) < taste[kind, ], n, dimnames = list(NULL, items))
d <- which(X, arr.ind = TRUE)
long <- data.frame(id = d[, 1], item = items[d[, 2]])
long <- long[order(long$id, long$item), ]
write.csv(long, "rules_R_data.csv", row.names = FALSE)
tr <- as(split(long$item, long$id), "transactions")
take <- function(...) {
  r <- apriori(tr, parameter = list(...), control = list(verbose = FALSE))
  q <- interestMeasure(r, c("leverage", "conviction", "fishersExactTest"), tr)
  data.frame(lhs = sapply(as(lhs(r), "list"), paste, collapse = " "),
             rhs = unlist(as(rhs(r), "list")), quality(r), q,
             redundant = is.redundant(r))
}
s <- apriori(tr, parameter = list(supp = 0.15, target = "frequent itemsets"),
             control = list(verbose = FALSE))
out <- list(
  versions = list(R = as.character(getRversion()),
                  arules = as.character(packageVersion("arules"))),
  n = length(tr),
  default = take(supp = 0.1, conf = 0.8),
  short = take(supp = 0.2, conf = 0.5, maxlen = 3, minlen = 2),
  itemsets = data.frame(items = sapply(as(items(s), "list"), paste, collapse = " "),
                        quality(s)))
write_json(out, "rules_R.json", digits = NA, dataframe = "columns", auto_unbox = TRUE)
print(sapply(out[3:5], nrow))
