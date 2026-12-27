# Option values of sp.rd2d / sp.boundary_rd / sp.rd2d_bw against R rd2d.
# The calls are the ones listed in opt27_rd_rd2d_cells.json, which the Python
# test reads too; only the names of the arguments are translated here.
# Data: rd_open_bd.csv, rd_open_bd_mass.csv (0.05 lattice), and the first of
# them with every 17th outcome, 23rd score and 29th cluster / take-up removed.
#   Rscript tests/reference_parity/_fixtures/_generate_opt27_rd_rd2d.R
suppressMessages({
  library(rd2d)
  library(jsonlite)
})
fx <- "tests/reference_parity/_fixtures"
cells <- read_json(file.path(fx, "opt27_rd_rd2d_cells.json"))
data <- list(
  full = read.csv(file.path(fx, "rd_open_bd.csv")),
  mass = read.csv(file.path(fx, "rd_open_bd_mass.csv"))
)
miss <- data$full
i <- seq_len(nrow(miss))
miss$y[i %% 17 == 0] <- NA
miss$yf[i %% 17 == 0] <- NA
miss$x1[i %% 23 == 0] <- NA
miss$g[i %% 29 == 0] <- NA
miss$takeup[i %% 29 == 0] <- NA
data$missing <- miss

bb <- c(-0.6, -0.3, 0, 0.3, 0.6)
b_all <- cbind(bb, 0.3 * bb)
same <- c("p", "q", "kernel", "kernel_type", "vce", "bwselect", "method", "masspoints",
          "fitmethod", "bwparam", "scaleregul", "scalebiascrct", "stdvars", "cqt", "side",
          "bwcheck")
num <- function(x) lapply(as.data.frame(x), as.numeric)

run <- function(kind, cell) {
  d <- data[[if (is.null(cell$data)) "full" else cell$data]]
  # rd2d() drops the rows without a cluster; rd2d.distance() pools them into
  # one more cluster (see missing_cluster below), so they are dropped here
  if (kind == "distance" && !is.null(cell$cluster)) d <- d[!is.na(d$g), ]
  y <- d[[if (is.null(cell$y)) "y" else cell$y]]
  b <- if (is.null(cell$points)) b_all else b_all[3, , drop = FALSE]
  J <- nrow(b)
  a <- list()
  for (k in names(cell)) {
    v <- cell[[k]]
    if (k %in% same) a[k] <- list(v)  # keeps bwcheck = NULL
    if (k == "deriv") a$deriv <- unlist(v)
    if (k == "tangvec") a$tangvec <- matrix(unlist(v), J, 2, byrow = TRUE)
    if (k == "cluster") a$cluster <- d$g
    if (k == "fuzzy") a$fuzzy <- d$takeup
    if (k == "kink_unknown") a$kink.unknown <- rep(unlist(v), length.out = 2)
    if (k == "kink_position") a$kink.position <- unlist(v) + 1
    if (k == "h") {
      v <- unlist(v)
      a$h <- if (length(v) == 1) v else matrix(v, J, length(v), byrow = TRUE)
    }
  }
  loc <- kind %in% c("location", "bw_location")
  if (loc) {
    a <- c(list(y, cbind(d$x1, d$x2), d$t, b), a)
  } else {
    D <- sapply(seq_len(J), function(j)
      sqrt((d$x1 - b[j, 1])^2 + (d$x2 - b[j, 2])^2) * (2 * d$t - 1))
    a <- c(list(y, D, b = b), a)
  }
  if (kind == "bw_location") return(num(suppressWarnings(do.call(rdbw2d, a))$bws))
  if (kind == "bw_distance") return(num(suppressWarnings(do.call(rdbw2d.distance, a))$bws))
  a$params.cov <- if (is.null(cell$fuzzy)) "main" else c("main", "itt", "fs")
  if (kind == "distance") a$cbands <- FALSE
  r <- suppressWarnings(do.call(if (loc) rd2d else rd2d.distance, a))
  invisible(capture.output(s <- suppressWarnings(summary(r, WBATE = rep(1, J)))))
  list(main = num(r$main), average = num(s$tables$main["WBATE", , drop = FALSE]))
}

out <- list()
for (kind in c("location", "distance", "bw_location", "bw_distance")) {
  out[[kind]] <- lapply(cells[[kind]], function(cell)
    tryCatch(run(kind, cell), error = function(e) list(error = conditionMessage(e))))
}
# what rd2d.distance() does with a missing cluster: the same as a new id
pooled <- function(g) {
  D <- sapply(seq_along(bb), function(j)
    sqrt((data$full$x1 - b_all[j, 1])^2 + (data$full$x2 - b_all[j, 2])^2) *
      (2 * data$full$t - 1))
  r <- suppressWarnings(rd2d.distance(data$full$y, D, b = b_all, cluster = g,
                                      cbands = FALSE, params.cov = "main"))
  r$main$std.err.q
}
out$missing_cluster <- list(missing = pooled(miss$g),
                            new_id = pooled(ifelse(is.na(miss$g), 999, miss$g)))
out$meta <- list(R = R.version.string, rd2d = as.character(packageVersion("rd2d")))
write_json(out, file.path(fx, "opt27_rd_rd2d_R.json"), digits = I(17), auto_unbox = TRUE,
           na = "string")
for (k in names(out)) for (n in names(out[[k]]))
  if (is.list(out[[k]][[n]]) && !is.null(out[[k]][[n]]$error)) cat(k, n, out[[k]][[n]]$error, "\n")
