# Reference numbers of test_opt27_discovery_R_parity.py.
#
# * bk: pcalg::pc() on the Gaussian data sets, plain, with fixedGaps, and with
#   background knowledge: every undirected edge of the plain CPDAG directed
#   each way in turn by pcalg::addBgKnowledge(). fixedEdges on a pair that the
#   plain search separates. Matrices are stored row by row, 1 at [i, j] for
#   i -> j and at both places for i - j.
# * cr: pcalg::pc() and fci() on the categorical data with the Cressie-Read
#   test. Composed: observed and expected counts of stats::chisq.test in each
#   stratum of the conditioning set, exponent 2/3, summed over strata, degrees
#   of freedom from the levels present.
# * anm, resit: residuals of lm() on the standardised columns, straight line
#   and cubic regression spline (splines::bs, five interior knots at the
#   sextiles).
# * icp: InvariantCausalPrediction::ICP on the designs of icp_data.csv, every
#   accepted set. mgcv::gam with k = 6 on nonlinear_icp_data.csv and the exact
#   Kolmogorov-Smirnov p-value of its residuals (first environment against the
#   second in designs 0 and 2, each against the rest elsewhere).
# * averaged: bnlearn::averaged.network on the edge strengths of
#   bootstrap_edges_bnlearn_R.json at several thresholds.
# * ges_strength: bnlearn::custom.strength of the pcalg::ges graphs of the 40
#   resamples of bootstrap_edges_resamples.json.
# * chain: a -> c -> b with 1,000 rows. gaussCItest() accepts a _||_ b | c, and
#   pc(fixedGaps = a - b) draws the collider a -> c <- b.
# * mixture: upper tail of the weighted chi-square limit of HSIC and of the
#   kernel CI test. Composed: kernels and eigenvalues in base R, tail by
#   CompQuadForm::imhof().
#
#   Rscript tests/reference_parity/_fixtures/_generate_opt27_discovery.R
suppressMessages({
  library(pcalg); library(bnlearn); library(splines); library(mgcv)
  library(InvariantCausalPrediction); library(jsonlite)
})
here <- "tests/reference_parity/_fixtures"
D <- read.csv(file.path(here, "opt27_discovery_data.csv"))
part <- function(id) {
  d <- D[D$case == id, -1]
  d <- d[, colSums(is.na(d)) == 0, drop = FALSE]
  rownames(d) <- NULL
  d
}
adj <- function(g) unname((as(g, "matrix") != 0) * 1)

bk <- list()
for (id in paste0("g", 0:9)) {
  d <- part(id)
  p <- ncol(d)
  ss <- list(C = cor(d), n = nrow(d))
  run <- function(...) pc(ss, indepTest = gaussCItest, alpha = 0.01,
                          labels = colnames(d), skel.method = "stable", ...)
  g <- adj(run()@graph)
  known <- list()
  for (i in 1:p) for (j in 1:p) if (g[i, j] == 1 && g[j, i] == 1) {
    new <- addBgKnowledge(t(`dimnames<-`(g, list(names(d), names(d)))),
                          x = names(d)[i], y = names(d)[j])
    known[[length(known) + 1]] <- list(from = i - 1, to = j - 1,
                                       ok = !is.null(new),
                                       cpdag = if (is.null(new)) NULL else unname(t(new)))
  }
  pairs <- which(g == 1 & upper.tri(g), arr.ind = TRUE)
  free <- which(g == 0 & t(g) == 0 & upper.tri(g), arr.ind = TRUE)
  first <- which((g == 1 | t(g) == 1) & upper.tri(g), arr.ind = TRUE)[1, ]
  gaps <- matrix(FALSE, p, p)
  gaps[first[1], first[2]] <- gaps[first[2], first[1]] <- TRUE
  row <- list(case = id, cpdag = g, known = known,
              gap = as.integer(first - 1), gap_cpdag = adj(run(fixedGaps = gaps)@graph))
  if (nrow(free)) {
    fixed <- matrix(FALSE, p, p)
    fixed[free[1, 1], free[1, 2]] <- fixed[free[1, 2], free[1, 1]] <- TRUE
    row$fixed <- as.integer(free[1, ] - 1)
    row$fixed_skeleton <- adj(pcalg::skeleton(ss, indepTest = gaussCItest,
      alpha = 0.01, labels = colnames(d), method = "stable", fixedEdges = fixed)@graph)
  }
  bk[[length(bk) + 1]] <- row
}

cressie_read <- function(x, y, S, suffStat) {
  d <- suffStat$d
  strata <- if (length(S)) interaction(d[, S], drop = TRUE) else factor(rep(1, nrow(d)))
  stat <- df <- 0
  for (s in levels(strata)) {
    tab <- table(factor(d[strata == s, x]), factor(d[strata == s, y]))
    if (min(dim(tab)) < 2) next
    r <- suppressWarnings(chisq.test(tab, correct = FALSE))
    O <- r$observed; E <- r$expected; l <- 2 / 3
    stat <- stat + 2 / (l * (l + 1)) * sum(O * ((O / E)^l - 1))
    df <- df + prod(dim(tab) - 1)
  }
  if (df == 0) 1 else pchisq(stat, df, lower.tail = FALSE)
}
cr <- lapply(paste0("c", 0:3), function(id) {
  d <- part(id)
  ss <- list(d = d)
  f <- fci(ss, indepTest = cressie_read, alpha = 0.05, labels = colnames(d))
  list(case = id,
       p01 = cressie_read(1, 2, NULL, ss), p01_2 = cressie_read(1, 2, 3, ss),
       p23_01 = cressie_read(3, 4, 1:2, ss),
       cpdag = adj(pc(ss, indepTest = cressie_read, alpha = 0.05,
                      labels = colnames(d), skel.method = "stable")@graph),
       pag = unname(t(f@amat)))
})

z <- function(v) (v - mean(v)) / sqrt(mean((v - mean(v))^2))
spline <- function(v) bs(v, knots = quantile(v, (1:5) / 6), degree = 3)
fit <- function(y, xs, kind) {
  M <- do.call(cbind, lapply(xs, function(v) if (kind == "linear") v else spline(v)))
  unname(residuals(lm(y ~ M)))
}
noise <- lapply(paste0("n", 0:1), function(id) {
  d <- as.data.frame(lapply(part(id), z))
  one <- function(kind) list(
    forward = fit(d$v0, list(d$v1), kind), backward = fit(d$v1, list(d$v0), kind),
    v0_on_v1_v2 = fit(d$v0, list(d$v1, d$v2), kind))
  list(case = id, linear = one("linear"), spline = one("spline"))
})

I0 <- read.csv(file.path(here, "icp_data.csv"))
icp <- lapply(sort(unique(I0$case)), function(k) {
  s <- I0[I0$case == k, ]
  xs <- setdiff(names(s), c("case", "env", "y"))
  xs <- xs[colSums(is.na(s[, xs])) == 0]
  r <- ICP(as.matrix(s[, xs]), s$y, s$env, alpha = 0.05, test = "normal",
           selection = "all", showAcceptedSets = FALSE, showCompletion = FALSE,
           stopIfEmpty = FALSE)
  list(case = k, columns = I(xs),
       accepted = unname(lapply(r$acceptedSets, function(a) I(xs[a]))))
})
N <- read.csv(file.path(here, "nonlinear_icp_data.csv"))
ctrl <- gam.control(epsilon = 1e-14, mgcv.tol = 1e-14, maxit = 1000,
                    newton = list(conv.tol = 1e-13, maxNstep = 5, maxSstep = 2,
                                  maxHalf = 60, use.svd = FALSE))
gam_k <- list()
for (k in 0:3) for (v in c("x1", "x2", "x3")) {
  s <- N[N$case == k, ]
  g <- gam(as.formula(sprintf("y ~ s(%s, k = 6)", v)), data = s, control = ctrl)
  r <- residuals(g)
  lev <- unique(s$env)
  use <- if (length(lev) == 2) lev[1] else lev
  p <- sapply(use, function(e) ks.test(r[s$env == e], r[s$env != e], exact = TRUE)$p.value)
  gam_k[[length(gam_k) + 1]] <- list(case = k, x = v, gcv = unname(g$gcv.ubre),
                                     rss = sum(r^2), p = min(1, length(use) * min(p)))
}

B <- fromJSON(file.path(here, "bootstrap_edges_bnlearn_R.json"))$procedure
averaged <- list()
for (key in c("gaussian_hc", "discrete_hc")) {
  s <- B[[key]]$strength
  nodes <- unique(c(s$from, s$to))
  st <- custom.strength(list(empty.graph(nodes)), nodes = nodes)
  for (i in seq_len(nrow(st))) {
    row <- s[s$from == st$from[i] & s$to == st$to[i], ]
    st$strength[i] <- row$strength; st$direction[i] <- row$direction
  }
  for (t in c(0.33, 0.6, 0.9)) {
    a <- arcs(skeleton(averaged.network(st, threshold = t)))
    averaged[[length(averaged) + 1]] <- list(
      key = key, threshold = t,
      pairs = unique(apply(a, 1, function(r) paste(sort(r), collapse = "-"))))
  }
}

# pcalg::ges (forward and backward phase) on the 40 resamples of the bootstrap
# fixture; an edge the class leaves undirected goes in both ways.
G <- read.csv(file.path(here, "bootstrap_edges_gaussian.csv"))
R0 <- fromJSON(file.path(here, "bootstrap_edges_resamples.json"),
               simplifyVector = FALSE)$gaussian
nets <- lapply(R0$index, function(idx) {
  m <- as.matrix(G[unlist(idx) + 1, ])
  a <- as(ges(new("GaussL0penObsScore", m), phase = c("forward", "backward"),
              iterate = FALSE)$essgraph, "matrix") * 1
  w <- which(a != 0, arr.ind = TRUE)
  e <- empty.graph(names(G))
  if (nrow(w)) arcs(e, check.cycles = FALSE, check.illegal = FALSE) <-
    cbind(names(G)[w[, 1]], names(G)[w[, 2]])
  e
})
s <- custom.strength(nets, nodes = names(G), cpdag = FALSE)
ges_strength <- lapply(which(s$strength > 0), function(i) list(
  from = s$from[i], to = s$to[i], strength = s$strength[i], direction = s$direction[i]))

C <- read.csv(file.path(here, "opt27_discovery_chain.csv"))
ss <- list(C = cor(C), n = nrow(C))
gap <- matrix(FALSE, 3, 3); gap[1, 3] <- gap[3, 1] <- TRUE
chain <- list(
  p_given_c = gaussCItest(1, 3, 2, ss),
  plain = adj(pc(ss, gaussCItest, 0.01, labels = names(C))@graph),
  fixed_gap = adj(pc(ss, gaussCItest, 0.01, labels = names(C), fixedGaps = gap)@graph))

d <- part("g6")[1:60, ]
gauss <- function(M, prec) exp(-0.5 * prec * as.matrix(dist(M))^2)
H <- diag(60) - 1 / 60
centred <- function(K) H %*% K %*% H
tail_of <- function(stat, w) {
  w <- w[w > 1e-12 * max(w)]
  CompQuadForm::imhof(stat, w, epsabs = 1e-10, epsrel = 1e-10, limit = 1e5)$Qq
}
eig <- function(K) pmax(eigen((K + t(K)) / 2, symmetric = TRUE, only.values = TRUE)$values, 0)
med <- function(v) { u <- sort(dist(v)^2); sqrt(u[length(u) %/% 2 + 1] / 2) }
Kx <- centred(gauss(d$v1, 1 / med(d$v1)^2)); Ky <- centred(gauss(d$v3, 1 / med(d$v3)^2))
h_stat <- sum(Kx * Ky) / 60
s0 <- scale(d)
Mx <- centred(gauss(s0[, "v1"], 1 / 0.8^2)); My <- centred(gauss(s0[, "v3"], 1 / 0.8^2))
prec <- 1 / 1.2^2
Rz <- 1e-3 * solve(centred(gauss(s0[, "v0"], prec)) + 1e-3 * diag(60))
Cx <- Rz %*% centred(gauss(cbind(s0[, "v1"], 0.5 * s0[, "v0"]), prec)) %*% Rz
Cy <- Rz %*% centred(gauss(s0[, "v3"], prec)) %*% Rz
mixture <- list(
  hsic = list(stat = h_stat, p = tail_of(h_stat, as.numeric(outer(eig(Kx), eig(Ky))) / 60^2)),
  kci = list(stat = sum(Mx * My),
             p = tail_of(sum(Mx * My), as.numeric(outer(eig(Mx), eig(My))) / 60)),
  kci_given_v0 = list(stat = sum(Cx * Cy), p = tail_of(sum(Cx * Cy), eig(Cx * Cy))))

write_json(list(
  versions = list(R = R.version.string, pcalg = as.character(packageVersion("pcalg")),
                  bnlearn = as.character(packageVersion("bnlearn")),
                  mgcv = as.character(packageVersion("mgcv"))),
  bk = bk, cr = cr, noise = noise, icp = icp, gam_k = gam_k, averaged = averaged,
  ges_strength = ges_strength,
  chain = chain, mixture = mixture),
  file.path(here, "opt27_discovery_R.json"), digits = NA, auto_unbox = TRUE)
