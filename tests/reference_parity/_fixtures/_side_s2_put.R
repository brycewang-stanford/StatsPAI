# Writer shared by the side_s2 R generators: put(key, values) appends one line
# per value (key, key[1], key[2] ... when there are several), 17 digits.
.side <- new.env(); .side$k <- character(0); .side$v <- character(0)
fx <- "tests/reference_parity/_fixtures/"
put <- function(k, v) {
  v <- as.numeric(unlist(v))
  if (!length(v)) stop("nothing to store under ", k)
  if (length(v) != 1) k <- paste0(k, "[", seq_along(v), "]")
  .side$k <- c(.side$k, k); .side$v <- c(.side$v, sprintf("%.17g", v))
}
save_side <- function(name)
  writeLines(c("key,value", paste(.side$k, .side$v, sep = ",")), paste0(fx, name))
# one line per named value: key.name
putn <- function(k, v) {
  if (is.null(names(v))) stop("no names under ", k)
  for (n in names(v)) put(paste(k, n, sep = "."), v[[n]])
}
