# Second-side references in R for
#   sp.predict_cate  lm / glm, composed S-, T- and X-learner
#   sp.lingam        rlingam::DirectLiNGAM (causal order, 40 data sets)
# Run from the repository root:
#   Rscript tests/reference_parity/_fixtures/_generate_side_s1_ml_R.R
# rlingam is not on CRAN; its two class files are fetched at a fixed commit
# into the private tree _ado_side_s1 (ignored by git) and sourced.
suppressMessages(library(jsonlite))
fix <- "tests/reference_parity/_fixtures"
out <- list()

tr <- read.csv(file.path(fix, "metalearner_train.csv"))
nw <- read.csv(file.path(fix, "metalearner_new.csv"))
q <- y ~ (x1 + x2 + x3)^2 + I(x1^2) + I(x2^2) + I(x3^2)
mu <- lapply(0:1, function(a) lm(q, tr[tr$d == a, ]))
out$s <- rep(unname(coef(lm(y ~ d + x1 + x2 + x3, tr))["d"]), nrow(nw))
out$t <- unname(predict(mu[[2]], nw) - predict(mu[[1]], nw))
tr$imp <- ifelse(tr$d == 1, tr$y - predict(mu[[1]], tr), predict(mu[[2]], tr) - tr$y)
tau <- lapply(0:1, function(a) predict(lm(imp ~ x1 + x2 + x3, tr[tr$d == a, ]), nw))
e <- predict(glm(d ~ x1 + x2 + x3, binomial, tr, control = list(epsilon = 1e-14)),
             nw, type = "response")
out$x <- unname(e * tau[[1]] + (1 - e) * tau[[2]])

sha <- "8f17a3c2dd431d809f7f6ed2acd672efc788e34d"
dir <- file.path(fix, "_ado_side_s1", "rlingam")
dir.create(dir, recursive = TRUE, showWarnings = FALSE)
tgz <- file.path(dir, "src.tgz")
if (!file.exists(tgz)) download.file(
  paste0("https://codeload.github.com/gkikuchi/rlingam/tar.gz/", sha),
  tgz, method = "curl", quiet = TRUE)
untar(tgz, exdir = dir)
for (f in c("BaseLiNGAM.R", "DirectLiNGAM.R"))
  source(file.path(dir, paste0("rlingam-", sha), "R", f))
# LINGAM_DATA: a folder holding make(0..39) of _generate_lingam_data.py as
# <seed>.csv, eight decimals, no header
dat <- Sys.getenv("LINGAM_DATA")
out$order <- list()
out$ols <- list()
for (s in 0:39) {
  X <- read.csv(file.path(dat, sprintf("%d.csv", s)), header = FALSE)
  m <- DirectLiNGAM$new()
  m$estimate_causal_order(X)
  k <- m$causal_order
  out$order[[as.character(s)]] <- k - 1
  b <- numeric(0)
  for (r in seq_along(k)[-1])
    b <- c(b, unname(coef(lm(X[[k[r]]] ~ as.matrix(X[k[seq_len(r - 1)]])))[-1]))
  out$ols[[as.character(s)]] <- b
}
write_json(out, file.path(fix, "side_s1_ml_R.json"), digits = I(17), auto_unbox = FALSE)
