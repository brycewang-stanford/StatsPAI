* Reference numbers of test_a_score_close_to_one_is_estimated_as_in_csdid
* (csdid 1.81). Run from the repository root.
import delimited tests/reference_parity/_fixtures/cs_near_overlap.csv, clear asdouble case(preserve)
foreach m in dripw stdipw {
    csdid y z, ivar(id) time(t) gvar(g) method(`m')
    matrix b = e(b)
    matrix V = e(V)
    display "`m' " %20.15g b[1,1] " " %20.15g sqrt(V[1,1])
}
