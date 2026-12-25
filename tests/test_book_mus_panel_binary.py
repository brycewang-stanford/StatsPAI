"""Random-effects logit / probit against Stata 18 ``xtlogit, re`` / ``xtprobit, re``.

Found replicating Cameron and Trivedi, *Microeconometrics Using Stata*
(2nd ed.), section 22.4. ``sp.panel_logit(method="re")`` integrated the
random effect with twelve Gauss-Hermite nodes centred at zero; Stata's
default (``intmethod(mvaghermite)``) centres and scales the nodes of each
panel by the posterior mean and standard deviation of its random effect.
On the RAND HIE panel (``sigma_u`` = 1.85) the fixed rule put ``child`` at
0.201134 against Stata's 0.193536 (3.9%), with no warning. Mean-variance
adaptive quadrature is now the default (``intmethod="mvaghermite"``); the
fixed rule is ``intmethod="ghermite"``.

Reference numbers: Stata 18.0 MP on the CSV of :func:`_panel` (written with
``DataFrame.to_csv(index=False)``; ``x1`` is rounded to four decimals so the
text round trip is exact). ``TIGHT`` stands for
``nrtolerance(1e-12) ltolerance(1e-13) tolerance(1e-13)``::

    import delimited "mus_panel_binary_synth.csv", clear asdouble
    xtset id t
    bysort id: egen double x1_mean = mean(x1)
    xtlogit y x1 x2, re                                  // logit_re
    xtlogit y x1 x2, re TIGHT                            // logit_re_tight
    matrix b0 = e(b)
    xtlogit y x1 x2, re from(b0) TIGHT                   // logit_re_tight_refit
    xtlogit y x1 x2, re vce(robust)                      // logit_re_robust
    xtlogit y x1 x2, re intmethod(ghermite)              // logit_re_gh
    xtlogit y x1 x2, re intmethod(ghermite) vce(robust)  // logit_re_gh_robust
    xtlogit y x1 x2, re intpoints(60)                    // logit_re_q60
    xtlogit y x1 x2, re intpoints(60) vce(robust)        // logit_re_q60_robust
    xtlogit y x1 x1_mean, re TIGHT                       // logit_cre_tight
    xtprobit yp x1 x2, re ...                            // probit_*: the same
    xtprobit yp x1 x2, re intpoints(60) TIGHT [vce(robust)]  // probit_re_q60[_robust]

and on the book data (``mus218rhie.dta``)::

    global x lcoins ndisease female age lfam child
    xtlogit dmdu $x, re [TIGHT]                          // rhie_re[_tight]
    xtlogit dmdu $x, re vce(robust)                      // rhie_re_robust
    bysort id: egen double aveage = mean(age)            // avelfam, avechild alike
    xtlogit dmdu $x aveage avelfam avechild, re vce(robust) [TIGHT]
                                                         // rhie_cre_robust[_tight]
    xtprobit dmdu $x, re                                 // rhie_probit_re

The synthetic panel is the hard case on purpose: ``sigma_u`` = 2.5 (logit)
and 2.0 (probit, ``rho`` = 0.77), panels of 3 to 9 periods. What sets the
tolerances:

* With 60 nodes, and with ``intmethod(ghermite)``, the two programs agree to
  1e-6 or better in every reported number, robust standard errors included:
  the likelihood, scores and information are the same functions.
* Stata's default stopping rule (``nrtolerance(1e-5)``) leaves its estimates
  up to 2e-4 short (probit CRE here; 1.7e-6 on the book data). The
  ``TIGHT`` fits remove that: the book example then agrees to 4e-9 in the
  coefficients and 1e-8 in the standard errors.
* With twelve nodes the estimates depend on the iteration path: both programs
  stop re-adapting the nodes once the log likelihood moves by less than 1e-6
  and keep the nodes they have. StatsPAI follows Stata's path: the ``rho``
  search with the ``ghermite`` rule, and a line search that lengthens a
  rising step by 1/8, 1/4, 1/2, ... and halves a falling one, on re-adapted
  nodes (``STATA_PATH`` holds e(ll) after 0, 1, 2, ... iterations of
  ``xtlogit`` / ``xtprobit, re iterate(k)``). Refitting Stata from its own
  estimates (``from(b0)``) is another path and moves its estimates by 4e-5
  (probit); started there, StatsPAI lands on the refit.
* Stata's ``vce(robust)`` is recomputed at the estimates by ``melogit`` /
  ``meprobit, from(b) iter(0)`` (``_xt_robust.ado``), whose nodes are frozen
  in units of the standardised random effect
  (``_re_quadrature._robust_pieces``). Before StatsPAI did the same its
  robust standard errors at 12 nodes were 2e-4 (slopes) and 2.3e-3
  (``lnsig2u``) off on the book data, 1.1e-2 on the synthetic panel.
"""

import importlib
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

_req = importlib.import_module("statspai.panel._re_quadrature")

REF = {
    "logit_re": {
        "ll": -739.9954381020469,
        "sigma_u": 2.457790725636783,
        "rho": 0.6474109981908477,
        "b": {
            "x1": 1.025806963645764,
            "x2": -0.1223688420812064,
            "_cons": 0.2879544644296126,
            "lnsig2u": 1.79852573484054,
        },
        "se": {
            "x1": 0.0965625888625718,
            "x2": 0.3602020345922609,
            "_cons": 0.2604859326365066,
            "lnsig2u": 0.170819364211879,
        },
    },
    "logit_re_tight": {
        "ll": -739.9954381020466,
        "sigma_u": 2.457790740567898,
        "rho": 0.6474110009643349,
        "b": {
            "x1": 1.025806965132888,
            "x2": -0.1223688267770141,
            "_cons": 0.2879544339111528,
            "lnsig2u": 1.79852574699057,
        },
        "se": {
            "x1": 0.09656258901573367,
            "x2": 0.360202036457369,
            "_cons": 0.2604859337818226,
            "lnsig2u": 0.1708193643275062,
        },
    },
    "logit_re_tight_refit": {
        "ll": -739.9954436020623,
        "sigma_u": 2.45779112134128,
        "rho": 0.6474110716938127,
        "b": {
            "x1": 1.025807016281184,
            "x2": -0.1223707769650113,
            "_cons": 0.2879571186344266,
            "lnsig2u": 1.798526056840668,
        },
        "se": {
            "x1": 0.096562595374405,
            "x2": 0.3602026337901045,
            "_cons": 0.2604864796291397,
            "lnsig2u": 0.1708192571001718,
        },
    },
    "logit_re_robust": {
        "ll": -739.9954381020469,
        "sigma_u": 2.457790725636783,
        "rho": 0.6474109981908477,
        "b": {
            "x1": 1.025806963645764,
            "x2": -0.1223688420812064,
            "_cons": 0.2879544644296126,
            "lnsig2u": 1.79852573484054,
        },
        "se": {
            "x1": 0.09217509313341597,
            "x2": 0.3617589809107941,
            "_cons": 0.2675971099207261,
            "lnsig2u": 0.166841116305172,
        },
    },
    "logit_re_gh": {
        "ll": -740.0241579876115,
        "sigma_u": 2.458399038738329,
        "rho": 0.6475239714520303,
        "b": {
            "x1": 1.027274961611641,
            "x2": 0.1848839292086998,
            "_cons": 0.1756207509411551,
            "lnsig2u": 1.799020681645936,
        },
        "se": {
            "x1": 0.09717967353073023,
            "x2": 0.3435715680562972,
            "_cons": 0.2534667990029867,
            "lnsig2u": 0.1671673428972257,
        },
    },
    "logit_re_gh_robust": {
        "ll": -740.0241579876115,
        "sigma_u": 2.458399038738329,
        "rho": 0.6475239714520303,
        "b": {
            "x1": 1.027274961611641,
            "x2": 0.1848839292086998,
            "_cons": 0.1756207509411551,
            "lnsig2u": 1.799020681645936,
        },
        "se": {
            "x1": 0.0934838691162397,
            "x2": 0.3640589313320086,
            "_cons": 0.2787402883360749,
            "lnsig2u": 0.1722087333045259,
        },
    },
    "logit_re_q60": {
        "ll": -740.0005269050384,
        "sigma_u": 2.458162632496953,
        "rho": 0.6474800723944021,
        "b": {
            "x1": 1.025905689050501,
            "x2": -0.122233654445824,
            "_cons": 0.2878272810216019,
            "lnsig2u": 1.798828347037024,
        },
        "se": {
            "x1": 0.09657186627170226,
            "x2": 0.3609219988387677,
            "_cons": 0.2611228103006008,
            "lnsig2u": 0.1708025179774068,
        },
    },
    "logit_re_q60_robust": {
        "ll": -740.0005269050384,
        "sigma_u": 2.458162632496953,
        "rho": 0.6474800723944021,
        "b": {
            "x1": 1.025905689050501,
            "x2": -0.122233654445824,
            "_cons": 0.2878272810216019,
            "lnsig2u": 1.798828347037024,
        },
        "se": {
            "x1": 0.09220550463255664,
            "x2": 0.3629293016086985,
            "_cons": 0.268657282191618,
            "lnsig2u": 0.1664824438566264,
        },
    },
    "logit_cre_tight": {
        "ll": -713.5546448894607,
        "sigma_u": 2.145762316803994,
        "rho": 0.5832531334250735,
        "b": {
            "x1": 0.8863433349566288,
            "x1_mean": 2.616058350969306,
            "_cons": 0.2568522724598579,
            "lnsig2u": 1.526989763384914,
        },
        "se": {
            "x1": 0.09685333058397931,
            "x1_mean": 0.3773961807959998,
            "_cons": 0.1642797409675343,
            "lnsig2u": 0.1796081881102786,
        },
    },
    "probit_re": {
        "ll": -669.604660674139,
        "sigma_u": 1.845084044596355,
        "rho": 0.7729509744115993,
        "b": {
            "x1": 0.5218653801170695,
            "x2": 0.7786353256076998,
            "_cons": -0.4139055371070311,
            "lnsig2u": 1.225049658163504,
        },
        "se": {
            "x1": 0.05819598531063978,
            "x2": 0.2686802154681466,
            "_cons": 0.1933738204281558,
            "lnsig2u": 0.1755886101766406,
        },
    },
    "probit_re_tight": {
        "ll": -669.6046606741352,
        "sigma_u": 1.845084307437231,
        "rho": 0.7729510244125514,
        "b": {
            "x1": 0.5218653981515213,
            "x2": 0.7786360108654153,
            "_cons": -0.4139059207001601,
            "lnsig2u": 1.225049943072863,
        },
        "se": {
            "x1": 0.05819598752680121,
            "x2": 0.2686802640899928,
            "_cons": 0.193373849660867,
            "lnsig2u": 0.1755886225092351,
        },
    },
    "probit_re_tight_refit": {
        "ll": -669.6046971594892,
        "sigma_u": 1.845087686818729,
        "rho": 0.7729516672803827,
        "b": {
            "x1": 0.5218660403211113,
            "x2": 0.7786625123834616,
            "_cons": -0.4139209916373299,
            "lnsig2u": 1.225053606188299,
        },
        "se": {
            "x1": 0.05819596059793711,
            "x2": 0.2686822504160704,
            "_cons": 0.1933757438122964,
            "lnsig2u": 0.1755890167742948,
        },
    },
    "probit_re_robust": {
        "ll": -669.604660674139,
        "sigma_u": 1.845084044596355,
        "rho": 0.7729509744115993,
        "b": {
            "x1": 0.5218653801170695,
            "x2": 0.7786353256076998,
            "_cons": -0.4139055371070311,
            "lnsig2u": 1.225049658163504,
        },
        "se": {
            "x1": 0.05618224955394323,
            "x2": 0.2697349469360465,
            "_cons": 0.1962882970119188,
            "lnsig2u": 0.1772249626382627,
        },
    },
    "probit_re_gh": {
        "ll": -672.4525608774231,
        "sigma_u": 1.687694476182104,
        "rho": 0.7401458529321913,
        "b": {
            "x1": 0.5065260519802347,
            "x2": 0.913449264579892,
            "_cons": -0.4033126377102245,
            "lnsig2u": 1.046726764538574,
        },
        "se": {
            "x1": 0.05675626010454633,
            "x2": 0.2808571067012456,
            "_cons": 0.1554268706624707,
            "lnsig2u": 0.1472250030596199,
        },
    },
    "probit_re_q60": {
        "ll": -669.6135667994723,
        "sigma_u": 1.845128708822404,
        "rho": 0.772959470797921,
        "b": {
            "x1": 0.521816344345876,
            "x2": 0.7742319769980742,
            "_cons": -0.4114117436579232,
            "lnsig2u": 1.225098071877331,
        },
        "se": {
            "x1": 0.0582189276239991,
            "x2": 0.2697481793974802,
            "_cons": 0.1941952161011785,
            "lnsig2u": 0.1756403214753506,
        },
    },
    "probit_re_q60_robust": {
        "ll": -669.6135667994723,
        "sigma_u": 1.845128708822404,
        "rho": 0.772959470797921,
        "b": {
            "x1": 0.521816344345876,
            "x2": 0.7742319769980742,
            "_cons": -0.4114117436579232,
            "lnsig2u": 1.225098071877331,
        },
        "se": {
            "x1": 0.05620191711663163,
            "x2": 0.2700054983214674,
            "_cons": 0.197110584567448,
            "lnsig2u": 0.1753875722024864,
        },
    },
    "probit_cre_tight": {
        "ll": -644.9023300385594,
        "sigma_u": 1.631689364679827,
        "rho": 0.7269557613470404,
        "b": {
            "x1": 0.447317018948074,
            "x1_mean": 1.967529778182771,
            "_cons": 0.02428306574696502,
            "lnsig2u": 0.9792317963103864,
        },
        "se": {
            "x1": 0.05869121911457451,
            "x1_mean": 0.2743305077553331,
            "_cons": 0.1212509529702592,
            "lnsig2u": 0.1813962843236047,
        },
    },
    "rhie_re": {
        "ll": -10878.68729451457,
        "sigma_u": 1.845640015412173,
        "rho": 0.5087003055671279,
        "b": {
            "lcoins": -0.2403863838424666,
            "ndisease": 0.07815097738433933,
            "female": 0.4631004515716881,
            "age": 0.007344073591040993,
            "lfam": -0.302184054506299,
            "child": 0.1935356684999269,
            "_cons": 0.8629897569743307,
            "lnsig2u": 1.225652218323498,
        },
        "se": {
            "lcoins": 0.01628363499750102,
            "ndisease": 0.005545570319945542,
            "female": 0.06632093030358978,
            "age": 0.003150756468955892,
            "lfam": 0.06447211180264996,
            "child": 0.1002266655474446,
            "_cons": 0.1568967551752379,
            "lnsig2u": 0.04908977041943893,
        },
    },
    "rhie_re_tight": {
        "ll": -10878.68729451401,
        "sigma_u": 1.84563946695084,
        "rho": 0.5087001570291279,
        "b": {
            "lcoins": -0.240386105715264,
            "ndisease": 0.0781509631825358,
            "female": 0.4630999298733828,
            "age": 0.007344075912019722,
            "lfam": -0.3021839423885149,
            "child": 0.193535572708304,
            "_cons": 0.8629883072669888,
            "lnsig2u": 1.225651623991548,
        },
        "se": {
            "lcoins": 0.01628362901327008,
            "ndisease": 0.005545568774479389,
            "female": 0.06632091189717738,
            "age": 0.003150755746240464,
            "lfam": 0.06447209588070979,
            "child": 0.1002266452215908,
            "_cons": 0.1568967149395862,
            "lnsig2u": 0.04908976454220625,
        },
    },
    "rhie_re_robust": {
        "ll": -10878.68729451457,
        "sigma_u": 1.845640015412173,
        "rho": 0.5087003055671279,
        "b": {
            "lcoins": -0.2403863838424666,
            "ndisease": 0.07815097738433933,
            "female": 0.4631004515716881,
            "age": 0.007344073591040993,
            "lfam": -0.302184054506299,
            "child": 0.1935356684999269,
            "_cons": 0.8629897569743307,
            "lnsig2u": 1.225652218323498,
        },
        "se": {
            "lcoins": 0.01631795483604472,
            "ndisease": 0.005738787123307695,
            "female": 0.06681505300320112,
            "age": 0.00317563627159246,
            "lfam": 0.0675885265663272,
            "child": 0.101307965277665,
            "_cons": 0.1598342833844713,
            "lnsig2u": 0.04954811301845589,
        },
    },
    "rhie_cre_robust": {
        "ll": -10871.2815743397,
        "sigma_u": 1.848647563106792,
        "rho": 0.5095141431007701,
        "b": {
            "lcoins": -0.2411554538204111,
            "ndisease": 0.07840514905052443,
            "female": 0.4619598576347901,
            "age": -0.03423420854004779,
            "lfam": 0.5008040475313735,
            "child": 0.2949540933448921,
            "aveage": 0.04042385218310184,
            "avelfam": -0.8380219850465727,
            "avechild": -0.151068600496961,
            "_cons": 0.9578036012648032,
            "lnsig2u": 1.228908649551587,
        },
        "se": {
            "lcoins": 0.01634517494794619,
            "ndisease": 0.005789422124187297,
            "female": 0.06695477552510568,
            "age": 0.01856976702391616,
            "lfam": 0.2742920905773401,
            "child": 0.1783422416662915,
            "aveage": 0.01895546329003137,
            "avelfam": 0.2833541562671199,
            "avechild": 0.2173880926605399,
            "_cons": 0.17160463430489,
            "lnsig2u": 0.04955559900158248,
        },
    },
    "rhie_cre_robust_tight": {
        "ll": -10871.28157433914,
        "sigma_u": 1.848646979396128,
        "rho": 0.5095139852828542,
        "b": {
            "lcoins": -0.2411551802269985,
            "ndisease": 0.07840513573098509,
            "female": 0.4619593421924513,
            "age": -0.0342342213418725,
            "lfam": 0.5008041658308839,
            "child": 0.2949541082683269,
            "aveage": 0.04042386719625285,
            "avelfam": -0.8380219651735179,
            "avechild": -0.1510687316935161,
            "_cons": 0.9578021355311864,
            "lnsig2u": 1.228908018051276,
        },
        "se": {
            "lcoins": 0.01634516763190298,
            "ndisease": 0.005789420189565985,
            "female": 0.06695475544423705,
            "age": 0.0185697631358339,
            "lfam": 0.2742920352017915,
            "child": 0.1783422083273224,
            "aveage": 0.01895545920484253,
            "avelfam": 0.2833540971150077,
            "avechild": 0.2173880442489463,
            "_cons": 0.1716045773650252,
            "lnsig2u": 0.04955558769881111,
        },
    },
    "rhie_probit_re": {
        "ll": -10876.37176852005,
        "sigma_u": 1.075066352021121,
        "rho": 0.5361281190102428,
        "b": {
            "lcoins": -0.138739035173862,
            "ndisease": 0.04510358918180093,
            "female": 0.2677921048171523,
            "age": 0.004213938094041369,
            "lfam": -0.1750601498618439,
            "child": 0.1124561418237846,
            "_cons": 0.5038684078135762,
            "lnsig2u": 0.1447647649703943,
        },
        "se": {
            "lcoins": 0.00937702014446414,
            "ndisease": 0.003176664405070145,
            "female": 0.03834802809505874,
            "age": 0.001821562999706192,
            "lfam": 0.03725869079997404,
            "child": 0.05803149908976108,
            "_cons": 0.09068534427670089,
            "lnsig2u": 0.04735923643354035,
        },
    },
}


def _panel() -> pd.DataFrame:
    rng = np.random.default_rng(20261202)
    rows = []
    for i in range(250):
        n_t = int(rng.integers(3, 10))
        u = rng.normal()
        x2 = float(rng.integers(0, 2))
        for t in range(n_t):
            x1 = round(float(rng.normal()) + 0.3 * u, 4)
            e1, e2 = rng.uniform(), rng.normal()
            y = int(e1 < 1.0 / (1.0 + np.exp(-(0.4 + 0.8 * x1 - 0.6 * x2 + 2.5 * u))))
            yp = int(-0.2 + 0.5 * x1 + 0.4 * x2 + 2.0 * u + e2 > 0)
            rows.append((i + 1, t + 1, y, yp, x1, x2))
    return pd.DataFrame(rows, columns=["id", "t", "y", "yp", "x1", "x2"])


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    return _panel()


def _fit(df, link, x=("x1", "x2"), method="re", **kw):
    fn, y = (sp.panel_logit, "y") if link == "logit" else (sp.panel_probit, "yp")
    return fn(df, y, list(x), id="id", time="t", method=method, **kw)


def _worst(res, tag, what, names=None):
    """Largest relative gap to Stata over coefficients or standard errors."""
    ref = REF[tag][what]
    gaps = {}
    for name, value in ref.items():
        if names is not None and name not in names:
            continue
        if name == "lnsig2u":
            key = "lnsig2u" if what == "b" else "se_lnsig2u"
            ours = res.model_info[key]
        else:
            ours = (res.params if what == "b" else res.std_errors)[name]
        # A coefficient near zero is measured against its standard error.
        scale = max(abs(value), REF[tag]["se"][name]) if what == "b" else value
        gaps[name] = abs(float(ours) - value) / scale
    return max(gaps.values())


def _assert_fit(res, tag, rtol, ll_atol):
    assert _worst(res, tag, "b") < rtol
    assert _worst(res, tag, "se") < rtol
    assert res.model_info["log_likelihood"] == pytest.approx(
        REF[tag]["ll"], abs=ll_atol
    )
    assert res.model_info["sigma_u"] == pytest.approx(REF[tag]["sigma_u"], rel=rtol)
    assert res.model_info["rho"] == pytest.approx(REF[tag]["rho"], rel=rtol)


# ── the default is Stata's default ───────────────────────────────────────


@pytest.mark.parametrize(
    # Observed 1.1e-7 (logit) and 8.5e-9 (probit) with tight tolerances in
    # Stata; its default ones stop up to 9.4e-7 short.
    "link,rtol,rtol_default",
    [("logit", 5e-7, 1e-6), ("probit", 1e-7, 5e-6)],
)
def test_default_is_mvaghermite_and_matches_stata(panel, link, rtol, rtol_default):
    res = _fit(panel, link)
    assert res.model_info["intmethod"] == "mvaghermite"
    assert res.model_info["n_quadrature"] == 12
    assert res.model_info["converged"]
    _assert_fit(res, f"{link}_re_tight", rtol, 1e-7)
    _assert_fit(res, f"{link}_re", rtol_default, 1e-7)


# e(ll) after k = 0, 1, 2, ... iterations: Stata 18, iterate(k)
STATA_PATH = {
    "logit": [
        -756.447929673070,
        -740.162025810765,
        -739.995629544510,
        -739.995439967390,
        -739.995438102047,
    ],
    "probit": [
        -673.608662488747,
        -669.649752578893,
        -669.604685136553,
        -669.604675785166,
        -669.604660674139,
    ],
}


def _re_data(panel, link):
    y = panel["y" if link == "logit" else "yp"].to_numpy(float)
    X = np.column_stack([panel["x1"], panel["x2"], np.ones(len(panel))])
    return _req._REData(X, y, pd.factorize(panel["id"])[0])


@pytest.mark.parametrize("link", ["logit", "probit"])
@pytest.mark.parametrize("k", [1, 2, 3, 4])
def test_iterations_follow_stata(panel, link, k):
    """The log likelihood after each iteration is Stata's (2e-9 relative)."""
    d = _re_data(panel, link)
    out = _req._maximise_re(d, 12, link, "mvaghermite", k, 1e-12)
    assert out[1] == pytest.approx(STATA_PATH[link][k], abs=1e-6)


@pytest.mark.parametrize("link,rtol", [("logit", 2e-5), ("probit", 2e-6)])
def test_refit_from_stata_estimates_matches_stata_refit(panel, link, rtol):
    """``from(b0)``: the same start gives the same refit."""
    b = REF[f"{link}_re_tight"]["b"]
    start = np.array([b["x1"], b["x2"], b["_cons"], 0.5 * b["lnsig2u"]])
    d = _re_data(panel, link)
    theta = _req._maximise_re(d, 12, link, "mvaghermite", 100, 1e-12, start=start)[0]
    ref = REF[f"{link}_re_tight_refit"]["b"]
    ours = dict(zip(("x1", "x2", "_cons", "lnsig2u"), theta * [1, 1, 1, 2]))
    for name, value in ref.items():
        assert ours[name] == pytest.approx(value, rel=rtol), name


@pytest.mark.parametrize("link,rtol", [("logit", 5e-7), ("probit", 1e-7)])
def test_cre_matches_stata(panel, link, rtol):
    """``method='cre'`` is the RE model with the unit means added."""
    res = _fit(panel, link, x=("x1",), method="cre")
    assert list(res.params.index) == ["x1", "x1_mean", "_cons"]
    _assert_fit(res, f"{link}_cre_tight", rtol, 1e-6)


# ── where the two programs compute the same thing exactly ────────────────


@pytest.mark.parametrize("link", ["logit", "probit"])
def test_sixty_nodes_match_stata(panel, link):
    res = _fit(panel, link, n_quadrature=60)
    _assert_fit(res, f"{link}_re_q60", 1e-8 if link == "logit" else 1e-7, 1e-8)


@pytest.mark.parametrize("link", ["logit", "probit"])
def test_sixty_nodes_robust_se_match_stata(panel, link):
    res = _fit(panel, link, n_quadrature=60, robust="robust")
    assert _worst(res, f"{link}_re_q60_robust", "se") < 1e-7


@pytest.mark.parametrize("link", ["logit", "probit"])
def test_ghermite_matches_stata_ghermite(panel, link):
    """The non-adaptive rule stays available and is Stata's ``ghermite``."""
    with pytest.warns(UserWarning, match="sensitive to the quadrature rule"):
        res = _fit(panel, link, intmethod="ghermite")
    assert res.model_info["intmethod"] == "ghermite"
    _assert_fit(res, f"{link}_re_gh", 1e-6, 1e-8)


def test_ghermite_robust_se_match_stata(panel):
    with pytest.warns(UserWarning, match="sensitive to the quadrature rule"):
        res = _fit(panel, "logit", intmethod="ghermite", robust="robust")
    assert _worst(res, "logit_re_gh_robust", "se") < 1e-6


@pytest.mark.parametrize(
    # Stata's default tolerances stop short of the estimates at which the
    # sandwich is evaluated here: 5.2e-6 (logit) and 4.4e-5 (probit).
    "link,rtol",
    [("logit", 2e-5), ("probit", 1e-4)],
)
def test_default_robust_se_match_stata(panel, link, rtol):
    res = _fit(panel, link, robust="robust")
    assert _worst(res, f"{link}_re_robust", "b") < 2e-6
    assert _worst(res, f"{link}_re_robust", "se") < rtol


# ── accuracy: 12 adaptive nodes against the 60-node answer ───────────────


def test_twelve_adaptive_nodes_recover_the_sixty_node_answer(panel):
    """The case behind the report, in one number.

    The coefficient on the time-invariant ``x2`` is -0.12223 with 60 nodes.
    Twelve fixed nodes give +0.18488 in Stata and here (wrong sign); twelve
    adaptive nodes give -0.12237.
    """
    truth = REF["logit_re_q60"]["b"]["x2"]
    assert float(_fit(panel, "logit").params["x2"]) == pytest.approx(truth, abs=5e-4)
    with pytest.warns(UserWarning, match="sensitive to the quadrature rule"):
        fixed = float(_fit(panel, "logit", intmethod="ghermite").params["x2"])
    assert fixed == pytest.approx(REF["logit_re_gh"]["b"]["x2"], rel=1e-6)
    assert abs(fixed - truth) > 0.3


# ── the quadrature check ─────────────────────────────────────────────────


def test_fixed_nodes_on_the_hard_case_warn(panel):
    """``ghermite`` with 12 nodes is far off here, and says so."""
    with pytest.warns(UserWarning, match="sensitive to the quadrature rule"):
        res = _fit(panel, "logit", intmethod="ghermite")
    check = res.model_info["quadrature_check"]
    assert check["n_quadrature"] == 24
    assert check["max_rel_change"] > 0.1


def test_adaptive_default_does_not_warn(panel):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = _fit(panel, "probit")
    assert res.model_info["quadrature_check"]["max_rel_change"] < 1e-2


def test_quadrature_check_vanishes_with_enough_nodes(panel):
    """60 against 120 nodes: the same likelihood, the same maximum."""
    check = _fit(panel, "logit", n_quadrature=60).model_info["quadrature_check"]
    assert check["n_quadrature"] == 120
    assert abs(check["ll_change"]) < 1e-7
    assert check["max_rel_change"] < 1e-7


# ── internals: the derivatives are those of the likelihood ───────────────


@pytest.mark.parametrize("link", ["logit", "probit"])
@pytest.mark.parametrize("adaptive", [True, False])
def test_analytic_scores_and_hessian_are_derivatives(panel, link, adaptive):
    pb = importlib.import_module("statspai.panel._re_quadrature")
    df = panel[panel["id"] <= 60]
    X = np.column_stack([np.ones(len(df)), df["x1"], df["x2"]])
    codes, _ = pd.factorize(df["id"], sort=True)
    y = df["y" if link == "logit" else "yp"].to_numpy(dtype=float)
    d = pb._REData(X, y, codes)
    theta = np.array([0.2, 0.7, -0.3, 0.6])
    rule = pb._Rule(12)
    if adaptive:
        pb._adapt_rule(theta, d, rule, link, np.zeros(d.n_units), np.ones(d.n_units))
    ll, scores, hess = pb._re_derivatives(theta, d, rule, link)
    assert ll == pytest.approx(float(np.sum(pb._re_group_ll(theta, d, rule, link))))
    numeric = np.empty_like(scores)
    for j in range(theta.size):
        tc = theta.astype(complex)
        tc[j] += 1e-30j
        numeric[:, j] = np.imag(pb._re_group_ll(tc, d, rule, link)) / 1e-30
    np.testing.assert_allclose(scores, numeric, rtol=1e-9, atol=1e-11)
    h = 1e-6
    for j in range(theta.size):
        e = np.zeros(theta.size)
        e[j] = h
        up = pb._re_derivatives(theta + e, d, rule, link)[1].sum(axis=0)
        dn = pb._re_derivatives(theta - e, d, rule, link)[1].sum(axis=0)
        # Central difference of the analytic gradient: O(h^2) truncation.
        np.testing.assert_allclose(
            hess[:, j], (up - dn) / (2 * h), rtol=1e-6, atol=1e-6
        )


def test_adapted_nodes_are_the_posterior_moments(panel):
    """Fixed point: the rule reproduces the mean and sd that define it."""
    pb = importlib.import_module("statspai.panel._re_quadrature")
    X = np.column_stack([np.ones(len(panel)), panel["x1"], panel["x2"]])
    codes, _ = pd.factorize(panel["id"], sort=True)
    d = pb._REData(X, panel["y"].to_numpy(dtype=float), codes)
    theta = np.array([0.29, 1.03, -0.12, np.log(2.46)])
    rule = pb._Rule(12)
    mu, sd = pb._adapt_rule(
        theta, d, rule, "logit", np.zeros(d.n_units), np.ones(d.n_units)
    )
    lq = pb._re_log_terms(theta, d, rule, "logit")
    p = np.exp(lq - lq.max(axis=1)[:, None])
    p /= p.sum(axis=1)[:, None]
    mean = np.sum(p * rule.tau, axis=1)
    np.testing.assert_allclose(mean, mu, rtol=1e-8, atol=1e-9)
    np.testing.assert_allclose(
        np.sqrt(np.sum(p * (rule.tau - mean[:, None]) ** 2, axis=1)), sd, rtol=1e-8
    )


# ── interface ────────────────────────────────────────────────────────────


def test_row_order_does_not_matter(panel):
    a = _fit(panel, "logit", robust="robust")
    b = _fit(panel.sample(frac=1.0, random_state=3), "logit", robust="robust")
    np.testing.assert_allclose(a.params.values, b.params.values, rtol=1e-9)
    np.testing.assert_allclose(a.std_errors.values, b.std_errors.values, rtol=1e-9)


def test_lnsig2u_is_twice_log_sigma_u(panel):
    info = _fit(panel, "probit").model_info
    assert info["lnsig2u"] == pytest.approx(2.0 * np.log(info["sigma_u"]), rel=1e-14)
    assert info["se_lnsig2u"] == pytest.approx(
        2.0 * info["se_sigma_u"] / info["sigma_u"], rel=1e-14
    )


@pytest.mark.parametrize("fn", [sp.panel_logit, sp.panel_probit])
def test_bad_quadrature_arguments_are_refused(panel, fn):
    kw = dict(id="id", time="t", method="re")
    with pytest.raises(ValueError, match="intmethod"):
        fn(panel, "y", ["x1"], intmethod="laplace", **kw)
    with pytest.raises(ValueError, match="n_quadrature"):
        fn(panel, "y", ["x1"], n_quadrature=1, **kw)


# ── the book example ─────────────────────────────────────────────────────

_CACHE = Path(os.environ.get("MUS2_CACHE", Path.home() / ".cache" / "mus2-data"))
_RHIE = _CACHE / "mus218rhie.dta"
_X = ["lcoins", "ndisease", "female", "age", "lfam", "child"]


@pytest.fixture(scope="module")
def rhie() -> pd.DataFrame:
    if not _RHIE.exists():
        pytest.skip(f"{_RHIE} not available (Stata Press mus2 data)")
    df = pd.read_stata(_RHIE, convert_categoricals=False, convert_dates=False)
    return df[["id", "year", "dmdu"] + _X].astype(float)


def test_book_re_logit_matches_xtlogit(rhie):
    """MUS section 22.4: ``child`` was 0.201134 against Stata's 0.193536."""
    res = sp.panel_logit(rhie, "dmdu", _X, id="id", time="year", method="re")
    ref = REF["rhie_re_tight"]
    assert _worst(res, "rhie_re_tight", "b") < 1e-8  # 6e-11 observed
    assert _worst(res, "rhie_re_tight", "se") < 1e-8  # 8e-11 observed
    assert res.model_info["log_likelihood"] == pytest.approx(ref["ll"], abs=1e-5)
    assert res.model_info["sigma_u"] == pytest.approx(ref["sigma_u"], rel=1e-7)
    assert res.model_info["rho"] == pytest.approx(ref["rho"], rel=1e-7)
    # Stata's default tolerances, the numbers the book prints: 1.7e-6.
    assert _worst(res, "rhie_re", "b") < 5e-6
    assert _worst(res, "rhie_re", "se") < 5e-6
    assert float(res.params["child"]) == pytest.approx(0.1935356684999269, rel=5e-6)


def test_book_re_logit_robust(rhie):
    res = sp.panel_logit(
        rhie, "dmdu", _X, id="id", time="year", method="re", robust="robust"
    )
    assert _worst(res, "rhie_re_robust", "b") < 5e-6
    # 2.2e-4 (2.3e-3 for lnsig2u) before the sandwich was Stata's.
    assert _worst(res, "rhie_re_robust", "se") < 5e-6


def test_book_mundlak_logit_matches_xtlogit(rhie):
    """The CRE specification: ``avechild`` was -0.139649 against -0.151069."""
    m = rhie.copy()
    for v in ("age", "lfam", "child"):
        m[f"ave{v}"] = m.groupby("id")[v].transform("mean")
    xc = _X + ["aveage", "avelfam", "avechild"]
    res = sp.panel_logit(
        m, "dmdu", xc, id="id", time="year", method="re", robust="robust"
    )
    assert _worst(res, "rhie_cre_robust_tight", "b") < 1e-8  # 6e-11 observed
    assert _worst(res, "rhie_cre_robust_tight", "se") < 1e-7  # 4e-9 observed
    assert _worst(res, "rhie_cre_robust", "b") < 5e-6
    assert _worst(res, "rhie_cre_robust", "se") < 5e-6
    assert float(res.params["avechild"]) == pytest.approx(-0.151068600496961, rel=5e-6)
    assert res.model_info["log_likelihood"] == pytest.approx(
        REF["rhie_cre_robust"]["ll"], abs=1e-5
    )


def test_book_re_probit_matches_xtprobit(rhie):
    res = sp.panel_probit(rhie, "dmdu", _X, id="id", time="year", method="re")
    assert _worst(res, "rhie_probit_re", "b") < 1e-8
    assert _worst(res, "rhie_probit_re", "se") < 1e-8
    assert res.model_info["log_likelihood"] == pytest.approx(
        REF["rhie_probit_re"]["ll"], abs=1e-7
    )
