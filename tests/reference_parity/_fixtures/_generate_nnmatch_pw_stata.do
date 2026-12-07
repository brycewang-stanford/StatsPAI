* ---------------------------------------------------------------------------
* Reference numbers for tests/reference_parity/test_nnmatch_weights_ado_parity.py
*
* SSC nnmatch (Abadie, Drukker, Herr & Imbens; nnmatch.ado 1.3.1) with
* probability weights on nnmatch_pw_data.csv: case 1 has continuous
* covariates, case 2 integer covariates with many ties. Each line prints
* the point estimate and e(se); the test embeds them.
*
* Run in Stata 18 from tests/reference_parity/_fixtures.
* ---------------------------------------------------------------------------
import delimited using nnmatch_pw_data.csv, clear
preserve
keep if case == 1
foreach spec in "tc(att) m(1)" "tc(att) m(2)" "tc(ate) m(1)" "tc(atc) m(2)" {
  foreach pop in "" "population" {
    foreach rob in "robust(2)" "" {
      quietly nnmatch y t x1 x2 [pw=w], `spec' `rob' `pop'
      display "`spec' `rob' `pop' b=" %20.15g el(e(b),1,1) " se=" %20.15g e(se)
    }
  }
}
quietly nnmatch y t x1 x2 [pw=w], tc(att) m(2) robust(2) population biasadj(bias)
display "bias att m2 rob2 pop b=" %20.15g el(e(b),1,1) " se=" %20.15g e(se)
quietly nnmatch y t x1 x2 [pw=w], tc(ate) m(1) robust(2) biasadj(bias)
display "bias ate m1 rob2 b=" %20.15g el(e(b),1,1) " se=" %20.15g e(se)
quietly nnmatch y t x1 x2 [pw=w], tc(ate) m(2) robust(1) population metric(maha)
display "maha ate m2 rob1 pop b=" %20.15g el(e(b),1,1) " se=" %20.15g e(se)
restore
keep if case == 2
foreach spec in "tc(att) m(1) robust(2) population" "tc(ate) m(3) robust(3) population" "tc(atc) m(2) robust(1)" "tc(att) m(4)" {
  quietly nnmatch y t x1 x2 [pw=w], `spec'
  display "`spec' b=" %20.15g el(e(b),1,1) " se=" %20.15g e(se)
}
