* Frozen Stata 18 reference for sp.spatial_iv (Stata spivregress).
*
* Data: Cameron & Trivedi (2022), Microeconometrics Using Stata 2e, ch. 26,
* mus226georgia.dta (159 Georgia counties). b6_spatial_iv_georgia.csv holds
* the five variables; b6_spatial_iv_georgia_edges.csv lists the county pairs
* that share a vertex (what `spmatrix create contiguity` builds from the
* shapefile). W is that binary matrix divided by its largest eigenvalue
* (Stata's default spectral normalisation); Wr is the row-standardised one.
*
* Run from the repository root:
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_b6_spatial_iv_stata.do
* Writes tests/reference_parity/_fixtures/b6_spatial_iv_stata.json
version 18
clear all
set type double
local FX "tests/reference_parity/_fixtures"

import delimited using "`FX'/b6_spatial_iv_georgia_edges.csv", clear varnames(1)
tempfile edges
save `edges'
import delimited using "`FX'/b6_spatial_iv_georgia.csv", clear varnames(1) ///
    case(preserve) asdouble
gen long row = _n
tempfile dat
save `dat'

mata: D = st_data(., ("_ID", "row"))
use `edges', clear
mata:
    E = st_data(., ("id_i", "id_j"))
    n = rows(D)
    B = J(n, n, 0)
    for (k = 1; k <= rows(E); k++) {
        i = select(D[., 2], D[., 1] :== E[k, 1])
        j = select(D[., 2], D[., 1] :== E[k, 2])
        B[i, j] = 1
        B[j, i] = 1
    }
    id = D[., 1]
end
use `dat', clear
spset _ID
spmatrix spfrommata W  = B id, normalize(spectral) replace
spmatrix spfrommata Wr = B id, normalize(row) replace

tempname fh
file open `fh' using "`FX'/b6_spatial_iv_stata.json", write replace
file write `fh' "{"
local first 1
foreach spec in het_W hom_W het_Wr {
    if "`spec'" == "het_W"  local opt "dvarlag(W) heteroskedastic"
    if "`spec'" == "hom_W"  local opt "dvarlag(W)"
    if "`spec'" == "het_Wr" local opt "dvarlag(Wr) heteroskedastic"
    spivregress hrate ln_population (poverty = gini), gs2sls `opt'
    matrix b = e(b)
    matrix V = e(V)
    if !`first' file write `fh' ","
    local first 0
    file write `fh' `""`spec'": {"coef": ["'
    forvalues k = 1/4 {
        if `k' > 1 file write `fh' ", "
        file write `fh' %24.16e (b[1, `k'])
    }
    file write `fh' "], " `""se": ["'
    forvalues k = 1/4 {
        if `k' > 1 file write `fh' ", "
        file write `fh' %24.16e (sqrt(V[`k', `k']))
    }
    file write `fh' "]}"
}
file write `fh' `", "order": ["poverty", "ln_population", "_cons", "W_hrate"]}"'
file close `fh'
