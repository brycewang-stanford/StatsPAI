# R DOS2 and iTOS (Rosenbaum; GPL-2, used as black boxes: outputs only)
# reference for sp.match_distance on match_distance_data.csv.
#   cd tests/reference_parity/_fixtures && Rscript _generate_match_distance_R.R
# Every matrix is treated-by-control in data order and is written row-major
# at 17 significant digits.
d <- read.csv("match_distance_data.csv")
z <- d$z
X <- cbind(d$x1, d$x2)
flat <- function(m) as.vector(t(unname(m)))

dm <- DOS2::mahal(z, X)
ds <- DOS2::smahal(z, X)
start <- iTOS::startcost(z)
im <- iTOS::addMahal(start, z, X)
res <- list(
  meta = list(R = R.version.string,
              DOS2 = as.character(packageVersion("DOS2")),
              iTOS = as.character(packageVersion("iTOS")),
              shape = dim(dm)),
  dos2_mahal = flat(dm),
  dos2_smahal = flat(ds),
  # penalised (linear) caliper of half a standard deviation of p
  dos2_addcaliper = flat(DOS2::addcaliper(dm, z, d$p, caliper = 0.5, penalty = 1000)),
  dos2_addcaliper_default = flat(DOS2::addcaliper(ds, z, d$p)),
  dos2_addalmostexact = flat(DOS2::addalmostexact(dm, z, d$f, mult = 10)),
  dos2_addalmostexact_m3 = flat(DOS2::addalmostexact(ds, z, d$f, mult = 3)),
  itos_addMahal = flat(im),
  itos_addNearExact = flat(iTOS::addNearExact(start, z, d$f, penalty = 50)),
  itos_addNearExact_default = flat(iTOS::addNearExact(im, z, d$f)),
  itos_addcaliper_default = flat(iTOS::addcaliper(start, z, d$p)),
  itos_addcaliper_width = flat(iTOS::addcaliper(start, z, d$p, caliper = 0.15,
                                                penalty = 20)),
  itos_addcaliper_asym = flat(iTOS::addcaliper(start, z, d$p, caliper = c(-0.05, 0.2),
                                               penalty = 20)),
  itos_addcaliper_onestep = flat(iTOS::addcaliper(start, z, d$p, caliper = 0.15,
                                                  penalty = 20, twostep = FALSE)),
  itos_addinteger = flat(iTOS::addinteger(start, z, d$iscore, penalty = 7)),
  itos_addquantile_default = flat(iTOS::addquantile(start, z, d$p)),
  itos_addquantile_pct = flat(iTOS::addquantile(start, z, d$x1,
                                                pct = c(0.1, 0.5, 0.75), penalty = 30)),
  itos_chain = flat(iTOS::addquantile(
    iTOS::addinteger(
      iTOS::addcaliper(iTOS::addNearExact(im, z, d$f, penalty = 40), z, d$p,
                       caliper = 0.1, penalty = 25),
      z, d$iscore, penalty = 3),
    z, d$p, penalty = 11))
)
writeLines(jsonlite::toJSON(res, digits = I(17), auto_unbox = TRUE, pretty = TRUE),
           "match_distance_R.json")
