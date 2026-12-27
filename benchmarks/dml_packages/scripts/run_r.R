# R DoubleML (R6, MIT) and R ddml (used as a black box, GPL) on the shared folds. Linear and logistic learners only:
# a random forest in R is not the random forest of scikit-learn, so its predictions could not be the same.
# Usage: Rscript run_r.R <data> <rlib>
a <- commandArgs(TRUE); .libPaths(c(a[2], .libPaths()))
suppressPackageStartupMessages({library(DoubleML); library(mlr3); library(mlr3learners); library(data.table); library(ddml)})
lgr::get_logger("mlr3")$set_threshold("error"); options(digits = 15)
for (p in c("DoubleML", "ddml", "mlr3", "mlr3learners")) cat("VERSION", p, as.character(packageVersion(p)), "\n")
cat("VERSION R", as.character(getRversion()), "\n")
res <- function(case, key, b, s) cat("RESULT", case, key, formatC(b, digits = 12, format = "g"), formatC(s, digits = 12, format = "g"), "\n")
try1 <- function(case, key, f) tryCatch({r <- f(); res(case, key, r[1], r[2])}, error = function(e) cat("ERROR", case, key, gsub("\n", " ", conditionMessage(e)), "\n"))
reg <- function() lrn("regr.lm"); clf <- function() lrn("classif.log_reg", predict_type = "prob", epsilon = 1e-14, maxit = 100)
sm <- function(f) {k <- sort(unique(f)); list(list(train_ids = lapply(k, function(j) which(f != j)), test_ids = lapply(k, function(j) which(f == j))))}
fit <- function(o, f) {o$set_sample_splitting(sm(f)); o$fit(); c(o$coef[1], o$se[1])}
xp <- c("age", "inc", "educ", "fsize", "marr", "twoearn", "db", "pira", "hown")
P <- fread(file.path(a[1], "pension.csv")); B <- fread(file.path(a[1], "bonus.csv")); S <- fread(file.path(a[1], "sim.csv")); C <- fread(file.path(a[1], "cluster.csv"))
cases <- list(pension = list(P, "net_tfa", "e401", xp), bonus = list(B, "y", "d", setdiff(names(B), c("y", "d", "fold"))), sim = list(S, "y", "d", paste0("x", 1:5)))
for (n in names(cases)) { k <- cases[[n]]; D <- k[[1]]; f <- D$fold
  dat <- double_ml_data_from_data_frame(D[, c(k[[2]], k[[3]], k[[4]]), with = FALSE], y_col = k[[2]], d_cols = k[[3]], x_cols = k[[4]])
  try1(n, "plr_linear", function() fit(DoubleMLPLR$new(dat, reg(), reg()), f))
  try1(n, "plr_logit", function() fit(DoubleMLPLR$new(dat, reg(), clf()), f))
  try1(n, "plr_linear_dml1", function() fit(DoubleMLPLR$new(dat, reg(), reg(), dml_procedure = "dml1"), f))
  try1(n, "irm_ate_linear", function() fit(DoubleMLIRM$new(dat, reg(), clf(), trimming_threshold = 0.01), f))
  try1(n, "irm_ate_linear_default_trimming", function() fit(DoubleMLIRM$new(dat, reg(), clf()), f))
  try1(n, "irm_att_linear", function() fit(DoubleMLIRM$new(dat, reg(), clf(), score = "ATTE", trimming_threshold = 0.01), f))
}
iv <- double_ml_data_from_data_frame(P[, c("net_tfa", "p401", "e401", xp), with = FALSE], y_col = "net_tfa", d_cols = "p401", z_cols = "e401", x_cols = xp)
try1("pension", "pliv_linear", function() fit(DoubleMLPLIV$new(iv, reg(), reg(), reg()), P$fold))
try1("pension", "iivm_linear", function() fit(DoubleMLIIVM$new(iv, reg(), clf(), clf(), subgroups = list(always_takers = FALSE, never_takers = TRUE), trimming_threshold = 0.01), P$fold))
two <- double_ml_data_from_data_frame(C[, c("y", "d1", "d2", paste0("x", 1:5)), with = FALSE], y_col = "y", d_cols = c("d1", "d2"), x_cols = paste0("x", 1:5))
o <- DoubleMLPLR$new(two, reg(), reg()); o$set_sample_splitting(sm(C$fold)); o$fit()
for (j in 1:2) res("cluster", paste0("two_treatments_d", j), o$coef[j], o$se[j])

# ---- ddml, black box ----
ols1 <- list(what = ols); glm1 <- list(what = mdl_glm, args = list(family = "binomial"))
te <- function(f) lapply(sort(unique(f)), function(k) which(f == k))
pick <- function(r, want = "^D|ATE|ATT|LATE") { t <- summary(r); co <- if (is.list(t) && !is.null(t$coefficients)) t$coefficients else unclass(t)
  if (length(dim(co)) == 3) co <- co[, , 1, drop = TRUE]
  if (is.null(dim(co))) return(co[1:2]); j <- grep(want, rownames(co))[1]; co[j, 1:2] }
for (n in names(cases)) { k <- cases[[n]]; D <- k[[1]]; f <- D$fold; y <- D[[k[[2]]]]; d <- D[[k[[3]]]]; X <- as.matrix(D[, k[[4]], with = FALSE])
  s1 <- list(subsamples = te(f)); arm <- list(y_X_D0 = list(subsamples = te(f[d == 0])), y_X_D1 = list(subsamples = te(f[d == 1])), D_X = s1, D = s1)
  try1(n, "ddml_plr_linear", function() pick(ddml_plm(y, d, X, ols1, sample_folds = 5, silent = TRUE, splits = list(y_X = s1, D1_X = s1))))
  try1(n, "ddml_irm_ate_linear", function() pick(ddml_ate(y, d, X, ols1, learners_DX = glm1, sample_folds = 5, silent = TRUE, splits = arm[1:3])))
  try1(n, "ddml_irm_att_linear", function() pick(ddml_att(y, d, X, ols1, learners_DX = glm1, sample_folds = 5, silent = TRUE, splits = arm)))
}
s1 <- list(subsamples = te(P$fold)); X <- as.matrix(P[, xp, with = FALSE])
try1("pension", "ddml_pliv_linear", function() pick(ddml_pliv(P$net_tfa, P$p401, P$e401, X, ols1, sample_folds = 5, silent = TRUE, splits = list(y_X = s1, D1_X = s1, Z1_X = s1))))
f0 <- list(subsamples = te(P$fold[P$e401 == 0])); f1 <- list(subsamples = te(P$fold[P$e401 == 1]))
try1("pension", "ddml_iivm_linear", function() pick(ddml_late(P$net_tfa, P$p401, P$e401, X, ols1, learners_DXZ = glm1, learners_ZX = glm1, sample_folds = 5, silent = TRUE,
  splits = list(y_X_Z0 = f0, y_X_Z1 = f1, D_X_Z0 = f0, D_X_Z1 = f1, Z_X = s1))))
