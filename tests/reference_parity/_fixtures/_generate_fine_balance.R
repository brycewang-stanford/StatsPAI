# Fine balance: DOS2::fine expands the distance matrix, optmatch::pairmatch
# finds the optimal pairing.
#   Rscript _generate_fine_balance.R   (in this folder)
suppressMessages({library(DOS2); library(optmatch); library(jsonlite)})
set.seed(12)
n1 <- 15; n0 <- 35
z <- c(rep(1, n1), rep(0, n0))
d <- data.frame(z, x = round(rnorm(50) + .8 * z, 2),
                g = c(sample(c("a", "b", "c"), n1, TRUE, c(.2, .3, .5)),
                      sample(c("a", "b", "c"), n0, TRUE, c(.45, .3, .25))))
write.csv(d, "fine_balance_data.csv", row.names = FALSE)
dist <- abs(outer(d$x[z == 1], d$x[z == 0], "-"))
dimnames(dist) <- list(which(z == 1), which(z == 0))
wide <- fine(dist, z, d$g, mult = 100)
rownames(wide) <- paste0("t", seq_len(nrow(wide))); colnames(wide) <- paste0("c", 1:n0)
total <- function(m, rows) {
  s <- as.character(pairmatch(m, data = data.frame(u = c(rownames(m), colnames(m)),
                                                  row.names = c(rownames(m), colnames(m)))))
  names(s) <- c(rownames(m), colnames(m)); out <- 0; used <- c()
  for (r in rownames(m)[rows]) {
    co <- intersect(names(s)[which(s == s[r])], colnames(m))
    out <- out + m[r, co]; used <- c(used, match(co, colnames(m))) }
  list(total = out, controls = as.integer(table(factor(d$g[z == 0][used], c("a", "b", "c")))))
}
plain <- dist; rownames(plain) <- paste0("t", 1:n1); colnames(plain) <- paste0("c", 1:n0)
options(optmatch_max_problem_size = Inf)
tol <- function(m, rows) total(m, rows)
out <- list(extras = unname(wide[-(1:n1), ]), fine = tol(wide, 1:n1), plain = tol(plain, 1:n1),
  treated = as.integer(table(factor(d$g[z == 1], c("a", "b", "c")))),
  versions = list(R = R.version.string, DOS2 = format(packageVersion("DOS2")),
                  optmatch = format(packageVersion("optmatch"))))
writeLines(toJSON(out, digits = 12, auto_unbox = TRUE), "fine_balance_R.json")
