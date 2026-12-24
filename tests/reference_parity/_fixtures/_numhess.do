* numhess, cmd(command) [step(#)]
*
* Standard errors from the log likelihood that an estimation command returns
* at given parameters (from() with iterate(0)), differenced with steps of
* step(), 2 step() and 4 step() around e(b), in units of 1 / sqrt(I_jj) with I
* the information e(V)^-1, and extrapolated. e(V) of a command that maximises
* with numerical derivatives
* carries their error; this one carries only the rounding of e(ll).
* The same differences give the gradient, and r(b) is e(b) moved by one Newton
* step, that is, the maximum of the command's own likelihood. from() must take
* e(b) as it is. Run after the command; returns r(b) and r(se).
capture program drop numhess
program define numhess, rclass
    syntax, cmd(string asis) [Step(real 0.02)]
    tempname b V e B H h1 h2 h3 g
    matrix `b' = e(b)
    matrix `V' = e(V)
    local K = colsof(`b')
    matrix `e' = J(1, `K', 0)
    matrix `H' = syminv(`V')
    forvalues i = 1/`K' {
        matrix `e'[1, `i'] = 1 / sqrt(`H'[`i', `i'])
    }
    forvalues l = 1/3 {
        local s = `step' * 2^(`l' - 1)
        matrix `h`l'' = J(`K', `K', 0)
        forvalues i = 1/`K' {
            forvalues j = `i'/`K' {
                local tot = 0
                foreach p in 1 -1 {
                    foreach q in 1 -1 {
                        matrix `B' = `b'
                        matrix `B'[1, `i'] = `B'[1, `i'] + `p' * `s' * `e'[1, `i']
                        matrix `B'[1, `j'] = `B'[1, `j'] + `q' * `s' * `e'[1, `j']
                        quietly `cmd' from(`B') iterate(0)
                        local tot = `tot' + `p' * `q' * e(ll)
                    }
                }
                matrix `h`l''[`i', `j'] = `tot' / (4 * `s'^2 * `e'[1, `i'] * `e'[1, `j'])
                matrix `h`l''[`j', `i'] = `h`l''[`i', `j']
            }
        }
    }
    matrix `g' = J(1, `K', 0)
    forvalues i = 1/`K' {
        forvalues l = 1/3 {
            local s = `step' * 2^(`l' - 1)
            matrix `B' = `b'
            matrix `B'[1, `i'] = `b'[1, `i'] + `s' * `e'[1, `i']
            quietly `cmd' from(`B') iterate(0)
            local d`l' = e(ll)
            matrix `B'[1, `i'] = `b'[1, `i'] - `s' * `e'[1, `i']
            quietly `cmd' from(`B') iterate(0)
            local d`l' = (`d`l'' - e(ll)) / (2 * `s' * `e'[1, `i'])
        }
        matrix `g'[1, `i'] = (16 * (4 * `d1' - `d2') / 3 - (4 * `d2' - `d3') / 3) / 15
    }
    matrix `H' = (16 * (4 * `h1' - `h2') / 3 - (4 * `h2' - `h3') / 3) / 15
    matrix `V' = syminv(-`H')
    matrix `B' = `b' + `g' * `V'
    tempname S
    matrix `S' = J(1, `K', 0)
    forvalues i = 1/`K' {
        matrix `S'[1, `i'] = sqrt(`V'[`i', `i'])
    }
    return matrix se = `S'
    return matrix b = `B'
end
