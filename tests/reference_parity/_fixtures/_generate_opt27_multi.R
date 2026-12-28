# Options of the multivariate, network and copula functions and of fit_scm
# (test_opt27_multi_R_parity.py)
#   Rscript tests/reference_parity/_fixtures/_generate_opt27_multi.R
# * label propagation: 4,000 runs of igraph::cluster_label_prop on the karate
#   club, number of communities and modularity.
# * qapy: sna::netlm(nullhyp = "qapy") with the coefficient as statistic, on
#   unrelated blocks of ten nodes of network_qap_*.csv; 5,000 permutations.
# * ogk: robustbase::covOGK with one and three steps.
# * recentred completion (composed): the fixed point in base R, svd() of the
#   completed table less its own means.
# * factors kept by eigenvalue: psych::principal with the number of eigenvalues
#   of eigen() above the threshold; the principal factors without iteration are
#   composed from solve() (squared multiple correlations) and eigen().
# * slow: igraph::page_rank on a star with damping near one, and hits_scores
#   on two unconnected stars whose strengths differ by 0.12 percent. Power
#   iteration needs far more than 1,000 steps for them.
# * mixture: copula::mixCopula.
# * logit of fit_scm: glm(binomial) and nnet::multinom on
#   opt27_design_ab.csv.
suppressMessages({library(igraph); library(sna); library(robustbase)
  library(psych); library(copula); library(nnet); library(jsonlite)})
fx <- "tests/reference_parity/_fixtures"
rd <- function(f, ...) read.csv(file.path(fx, f), ...)
out <- list()

A <- as.matrix(rd("network_karate_igraph.csv")); dimnames(A) <- NULL
g <- graph_from_adjacency_matrix(pmax(A, t(A)), "undirected")
set.seed(1)
runs <- replicate(4000, {m <- cluster_label_prop(g); c(length(m), igraph::modularity(m))})
out$label_prop <- list(counts = as.integer(table(factor(runs[1, ], 1:6))),
                       q_mean = mean(runs[2, ]), q_sd = sd(runs[2, ]))

m <- function(f) as.matrix(rd(sprintf("network_qap_%s.csv", f), header = FALSE))
set.seed(2)
a <- 1:10; b <- 11:20
f <- sna::netlm(m("Y")[a, a], list(m("X1")[b, b], m("X2")[b, b]), reps = 5000,
                nullhyp = "qapy", test.statistic = "beta")
out$qapy <- list(coef = f$coefficients, two_sided = f$pgreqabs, upper = f$pgreq)

x <- fromJSON(file.path(fx, "robust_cov_parity.json"))$x
for (k in c(1, 3)) {
  o <- covOGK(x, n.iter = k, sigmamu = scaleTau2)
  out$ogk[[paste0("k", k)]] <- list(center = o$wcenter, cov = as.vector(o$wcov),
    raw_center = o$center, raw_cov = as.vector(o$cov))
}

D <- as.matrix(rd("pca_impute_R_data.csv")); hole <- is.na(D)
sds <- apply(D, 2, sd, na.rm = TRUE)
for (case in list(c(2, 0, 1), c(1, 0, 0), c(3, 1.5, 1))) {
  s <- if (case[3] == 1) sds else rep(1, ncol(D))
  Z <- sweep(D, 2, s, "/")
  Z[hole] <- colMeans(Z, na.rm = TRUE)[col(Z)[hole]]
  for (i in 1:200000) {
    mu <- colMeans(Z); u <- svd(sweep(Z, 2, mu)); r <- seq_len(case[1])
    d <- pmax(u$d[r] - case[2], 0)
    fit <- u$u[, r, drop = FALSE] %*% (d * t(u$v[, r, drop = FALSE]))
    new <- sweep(fit, 2, mu, "+")[hole]
    step <- max(abs(new - Z[hole])); Z[hole] <- new
    if (step < 1e-14) break
  }
  out$recenter[[length(out$recenter) + 1]] <- list(rank = case[1],
    penalty = case[2], scale = case[3] == 1,
    filled = (sweep(Z, 2, s, "*"))[hole])
}

P <- D[complete.cases(D), ]; C <- cor(P)
ev <- eigen(C)$values
smc_ <- 1 - 1 / diag(solve(C)); H <- C; diag(H) <- smc_
eh <- eigen(H)
cuts <- c(pca = 0.5, pf = 0.2)
k1 <- sum(ev > cuts["pca"]); k2 <- sum(eh$values > cuts["pf"])
pr <- psych::principal(C, nfactors = k1, rotate = "none")
pa <- eh$vectors[, seq_len(k2), drop = FALSE] %*% diag(sqrt(eh$values[seq_len(k2)]), k2)
out$eigen <- list(values = ev, k_pca = k1, k_pf = k2, smc = eh$values,
  pcf = abs(unclass(pr$loadings)[, , drop = FALSE]), pf = abs(pa))

u <- cbind(c(.1, .35, .5, .8, .97), c(.2, .9, .45, .7, .99))
for (w in list(c(.3, .7), c(3, 1))) {
  mix <- mixCopula(list(claytonCopula(2), gumbelCopula(1.8)), w / sum(w))
  out$mix[[length(out$mix) + 1]] <- list(w = w, u = u, pdf = dCopula(u, mix),
                                         cdf = pCopula(u, mix))
}

B <- rd("opt27_design_ab.csv"); B <- B[complete.cases(B), ]
b <- glm(d ~ x1 + x2, binomial, B, control = list(epsilon = 1e-14))
B$cls <- factor(cut(B$y, quantile(B$y, 0:3 / 3), labels = c("a", "b", "c"),
                    include.lowest = TRUE))
l <- multinom(cls ~ x1 + x2, B, trace = FALSE, reltol = 1e-16, abstol = 1e-16,
              maxit = 5000)
out$logit <- list(p = as.numeric(fitted(b)), cls = as.character(B$cls),
                  multi = unname(fitted(l)))
W <- matrix(0, 9, 9); W[1, -1] <- W[-1, 1] <- 1
g <- graph_from_adjacency_matrix(W, "undirected")
B <- matrix(0, 9, 9); B[1, 2:5] <- 1; B[6, 7:9] <- c(1.154, 1.154, 1.154)
h <- hits_scores(graph_from_adjacency_matrix(B, "directed", weighted = TRUE))
out$slow <- list(star = W, damping = c(0.99, 0.999),
  pagerank = lapply(c(0.99, 0.999), function(a) page_rank(g, damping = a)$vector),
  two_stars = B, hub = h$hub / sum(h$hub),
  authority = h$authority / sum(h$authority))
write_json(out, file.path(fx, "opt27_multi_R.json"), digits = I(17),
           auto_unbox = TRUE)
