# dHSIC tests, and the pcalg graphs implied by the causal-learn p-values of
# kernel_ci_causal_learn.json. Run _generate_kernel_ci_data.py first.
suppressMessages({library(dHSIC); library(pcalg); library(jsonlite)})
D <- read.csv("kernel_ci_data.csv")
ref <- fromJSON("kernel_ci_causal_learn.json", simplifyVector = FALSE)
one <- function(l, method = "gamma", K = NULL) {
  r <- dhsic.test(l, method = method)
  list(stat = r$statistic, p = r$p.value, bw = as.numeric(r$bandwidth))
}
num <- function(v) matrix(as.numeric(v), ncol = NCOL(v))
hsic <- list(); graphs <- list()
for (s in names(ref$kci)) {
  X <- as.matrix(D[D$dataset == as.integer(s), -1])
  d <- ref$kci[[s]]$d; X <- X[, 1:d]
  hsic[[s]] <- list(
    ab = one(list(num(X[, 1]), num(X[, 2]))),
    cd = one(list(num(X[, 3]), num(X[, 4]))),
    abc = one(list(num(X[, 1]), num(X[, 2]), num(X[, 3]))),
    a_bc = one(list(num(X[, 1]), num(X[, 2:3]))),
    abcd = one(list(num(X[, 1]), num(X[, 2]), num(X[, 3]), num(X[, 4]))),
    ties = one(list(num(round(X[, 1])), num(round(X[, 2])))))
  key <- function(x, y, S) paste(min(x, y), max(x, y), paste(sort(S), collapse = "."))
  p <- list()
  for (t in ref$kci[[s]]$tests) p[[key(t$x, t$y, unlist(t$S))]] <- t$p
  look <- function(x, y, S, suffStat) p[[key(x - 1, y - 1, S - 1)]]
  lab <- letters[1:d]
  pcf <- pc(list(), indepTest = look, alpha = 0.05, labels = lab, u2pd = "relaxed",
            skel.method = "stable", maj.rule = FALSE, solve.confl = FALSE)
  sk <- pcalg::skeleton(list(), indepTest = look, alpha = 0.05, labels = lab)
  f <- fci(list(), indepTest = look, alpha = 0.05, labels = lab, doPdsep = TRUE)
  graphs[[s]] <- list(
    skeleton = unname((as(sk@graph, "matrix") != 0) * 1),
    cpdag = unname((as(pcf@graph, "matrix") != 0) * 1),
    pag = unname(f@amat))
}
out <- list(versions = list(R = as.character(getRversion()),
                            dHSIC = as.character(packageVersion("dHSIC")),
                            pcalg = as.character(packageVersion("pcalg"))),
            hsic = hsic, graphs = graphs)
write(toJSON(out, digits = NA, auto_unbox = TRUE), "kernel_ci_R.json")
