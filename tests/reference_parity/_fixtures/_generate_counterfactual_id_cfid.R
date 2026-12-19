# Reference for tests/reference_parity/test_counterfactual_id_cfid_parity.py.
#
# cfid (Tikka; GPL, black box), development version from GitHub
# santikka/cfid, on the queries of counterfactual_id_queries.json:
# cfid::identifiable(g, gamma, delta) with gamma the conjunction of the
# query's events and delta that of its conditioning events. Recorded per
# query: `id` (identifiable from the set of all interventional
# distributions), `undefined` (the conditioning event is inconsistent) and
# the formula as text.
#
# Use the development version: CRAN 0.1.8 answers the probability of
# necessity on X -> Y with the formula "0".
#
#   R_LIBS=<private lib> Rscript tests/reference_parity/_fixtures/_generate_counterfactual_id_cfid.R
suppressMessages({library(cfid); library(jsonlite)})
args <- commandArgs(trailingOnly = FALSE)
here <- dirname(sub("^--file=", "", args[grep("^--file=", args)]))
if (length(here) == 0) here <- "."
qs <- fromJSON(file.path(here, "counterfactual_id_queries.json"),
               simplifyVector = FALSE)
term <- function(e) {
  do <- unlist(e[[3]])
  if (length(do)) cf(e[[1]], e[[2]], do) else cf(e[[1]], e[[2]])
}
conj_of <- function(es) do.call(conj, lapply(es, term))
out <- lapply(qs, function(q) {
  spec <- paste(c(
    vapply(q$directed, function(p) paste(p[[1]], "->", p[[2]]), ""),
    vapply(q$bidirected, function(p) paste(p[[1]], "<->", p[[2]]), ""),
    unlist(q$nodes)), collapse = "; ")
  g <- dag(spec)
  r <- tryCatch(
    if (length(q$given)) identifiable(g, conj_of(q$event), conj_of(q$given))
    else identifiable(g, conj_of(q$event)),
    error = function(e) list(id = NA, undefined = NA,
                             formula = conditionMessage(e)))
  list(id = q$id, identifiable = r$id, undefined = r$undefined,
       formula = if (is.character(r$formula)) r$formula else format(r$formula))
})
write_json(list(R = R.version.string,
                cfid = as.character(packageVersion("cfid")),
                cfid_sha = packageDescription("cfid")$RemoteSha,
                results = out),
           file.path(here, "counterfactual_id_cfid_R.json"),
           auto_unbox = TRUE, na = "null")
