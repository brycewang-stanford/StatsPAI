# Reference values for tests/reference_parity/test_llm_dag_validate_parity.py
#
# sp.llm_dag_validate tests every declared edge a -> b with the Fisher-z
# partial-correlation test of a _||_ b | parents(b) \ {a}. pcalg::gaussCItest
# (the conditional-independence test of the PC algorithm; Kalisch, Maechler,
# Colombo, Maathuis, Buehlmann) returns the same p-value from the correlation
# matrix; bnlearn::ci.test(test = "zf") is a second implementation. The
# conditioning set of each edge is read off the declared graph here.
#
# Run from the repository root:
#   Rscript tests/reference_parity/_fixtures/_generate_llm_dag_validate_R.R

fx <- "tests/reference_parity/_fixtures"
suppressPackageStartupMessages({
  library(pcalg)
  library(bnlearn)
  library(jsonlite)
})
d <- read.csv(file.path(fx, "llm_dag_validate_data.csv"))
e <- read.csv(file.path(fx, "llm_dag_validate_edges.csv"), stringsAsFactors = FALSE)
suff <- list(C = cor(d), n = nrow(d))
col <- function(v) match(v, names(d))
rows <- lapply(seq_len(nrow(e)), function(k) {
  a <- e$parent[k]; b <- e$child[k]
  S <- setdiff(e$parent[e$child == b], a)
  p_pcalg <- gaussCItest(col(a), col(b), col(S), suff)
  p_bn <- if (length(S)) ci.test(a, b, S, data = d, test = "zf")$p.value
          else ci.test(a, b, data = d, test = "zf")$p.value
  list(parent = a, child = b, conditioning = as.list(S),
       p_pcalg = format(p_pcalg, digits = 17), p_bnlearn = format(p_bn, digits = 17))
})
out <- list(
  n = nrow(d), edges = rows,
  versions = list(R = R.version.string,
                  pcalg = as.character(packageVersion("pcalg")),
                  bnlearn = as.character(packageVersion("bnlearn")))
)
writeLines(toJSON(out, auto_unbox = TRUE, pretty = TRUE, digits = NA),
           file.path(fx, "llm_dag_validate_R.json"))
cat("wrote llm_dag_validate_R.json\n")
