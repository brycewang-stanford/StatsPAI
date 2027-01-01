gen rel = year - first_treat if first_treat > 0 & first_treat < .
gen co = first_treat if first_treat > 0
gen never = missing(co)
forvalues k = 5(-1)2 {
    gen F`k'event = rel == -`k'
}
forvalues k = 0/4 {
    gen L`k'event = rel == `k'
}
gen D = rel >= 0 & rel < .
gen D2 = D*x
gen st = mod(id, 7)
gen w = 1 + mod(id, 3)
gen n2 = never
replace n2 = 0 if id >= 58
gen c2 = co
replace c2 = 2015 if never & id >= 50
gen c3 = co
replace c3 = 2011 if id <= 4
gen neg = id - 30
gen swap = cond(mod(id, 2), 2014, 2015) + (id > 30)
gen cm = cond(id == 60, ., id)
gen x2 = x
replace x2 = . if mod(_n, 11) == 0
