* Stata pretrends 0.5.1 with its randomised plugin and with its own Mata
* quadrature, and the power at the slope that `pretrends power' returns.
* The plugin is a quasi-Monte-Carlo integrator: r(Power) moves with the seed.
* The undocumented option _skip_plugin integrates in Mata and does not.
* Input: the "stata" case of pretrends_tight_input.json.
* Run from the repository root:
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_pretrends_tight_Stata.do
version 18
clear all
set processors 1
matrix b = (0.060587209252999999, -0.073254011332999996, -0.108236333496, 0.046864393581000002, 0.25072739765099999, 0.23804529361999999, 0.21800752694200001)
matrix V = (0.019933590202549999, 0.010495878463412, 0.0031255680766512999, 0.0010608672580378999, -0.00029938585123808999, 0.0022784075512750999, 0.0045609444988658002 \ ///
    0.010495878463412, 0.010209262377861, 0.0035022239899621999, -0.00093395958975401, 9.0058950389958003e-06, 0.00048846237270575997, 0.0017250692632890001 \ ///
    0.0031255680766512999, 0.0035022239899621999, 0.0048885623255168001, 0.00051108813376314003, -0.00074513938478458996, 0.0019043951839426, -0.00022862041269388001 \ ///
    0.0010608672580378999, -0.00093395958975401, 0.00051108813376314003, 0.0064081009486628999, 0.0014924462682827, 0.0014056540338318001, 0.0015937146540343 \ ///
    -0.00029938585123808999, 9.0058950389958003e-06, -0.00074513938478458996, 0.0014924462682827, 0.016841623261848002, 0.0090479070236985006, 0.0045574182056990998 \ ///
    0.0022784075512750999, 0.00048846237270575997, 0.0019043951839426, 0.0014056540338318001, 0.0090479070236985006, 0.012230736393062, 0.0073174589161973998 \ ///
    0.0045609444988658002, 0.0017250692632890001, -0.00022862041269388001, 0.0015937146540343, 0.0045574182056990998, 0.0073174589161973998, 0.014026350402585999)
file open fh using "tests/reference_parity/_fixtures/pretrends_tight_Stata.csv", write text replace
file write fh "what,seed,slope,value" _n
forvalues s = 1/4 {
    set seed `s'
    pretrends, numpre(3) b(b) v(V) slope(.03) nocoefplot
    file write fh "power_plugin,`s',.03," %21.15e (r(Power)) _n
}
pretrends, numpre(3) b(b) v(V) slope(.03) nocoefplot _skip_plugin
file write fh "power_mata,0,.03," %21.15e (r(Power)) _n
file write fh "bayes_mata,0,.03," %21.15e (r(Bayes)) _n
pretrends power 0.5, numpre(3) b(b) v(V) _skip_plugin
scalar s0 = r(slope)
file write fh "slope_mata,0,," %21.15e (s0) _n
local s0 : display %21.15e s0
pretrends, numpre(3) b(b) v(V) slope(`s0') nocoefplot _skip_plugin
file write fh "power_at_slope,0," %21.15e (s0) "," %21.15e (r(Power)) _n
file close fh
