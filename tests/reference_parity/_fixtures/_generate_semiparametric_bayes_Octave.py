"""Fixtures for sp.semiparametric_bayes from Mueller and Norets's own code.

Reference: the replication package of Mueller and Norets, "Locally robust
semiparametrically efficient Bayesian inference" (Econometrica), Zenodo
record 18929290 (replication_package.zip, CC-BY-4.0). It is Matlab code;
here it runs as a black box under GNU Octave 11 with the Octave Forge
``statistics`` package (normrnd, wblrnd, trnd, mvnrnd).

What runs, and what does not
----------------------------
* Deterministic pieces, both of the paper's models:

  - Weibull regression (``fn_weibull_reg_model_and_data.m``, the Monte
    Carlo design of Table I, n = 250, data simulated by that file under
    Octave with the seed of ``mc_simulation_weibull_reg.m``);
  - Student-t partial regression (``t_partreg_model_and_data.m``, the
    incumbency application on ``resistant.txt``: four regressors of
    interest, year dummies as nuisance, the regressors of interest
    replaced by their residuals on the dummies).

  At two fixed parameter points the driver evaluates the model's
  log-likelihood per observation, the augmentation score s_gamma, the
  efficient score, log K(delta's_gamma), the priors, and the augmented
  log posterior given one set of rejected proposals
  (``logLklhdPriorAugHapprox.m``, with ``maxKaug`` set to 2 and to the
  code's 2.001), plus the semiparametrically efficient estimate.
  ``t_partreg_model_and_data.m`` also computes a maximum-likelihood
  estimate it never uses afterwards; Octave's fminsearch does not finish
  that 26-parameter search, so the driver shadows fminsearch with a
  call to Octave's fminunc (``stub/fminsearch.m``).
* The authors' samplers. ``PosteriorSimulatorAug.m`` and
  ``PosteriorSimulatorNoAug.m`` draw the parameter block by Hamiltonian
  Monte Carlo through Matlab's ``hmcSampler`` (Statistics and Machine
  Learning Toolbox), which Octave does not have: every script of the
  package fails there (``'hmcSampler' undefined``). The package's other
  option, ``HMC1RW0flag = 0``, is a random-walk Metropolis-Hastings step
  with a Hessian-based proposal (``RWHupdate.m``); it reads
  ``m.Log_prior_theta_Hessian`` / ``m.Log_prior_delta_Hessian``, which
  the Weibull model file does not define, so the driver sets them to the
  model's own prior precisions (0.01 I and 25 I).

T3 seed-replication study (design fixed before it was run)
----------------------------------------------------------
Data: the n = 250 Weibull data above (``semiparametric_bayes_weibull_data.csv``).
Model and priors: the authors' (theta = (beta, log alpha) ~ N(0, 100 I),
delta ~ N(0, I / 25)), which are sp's defaults.
Reference: ``PosteriorSimulatorAug(m, y, X, 40000, 0, 40000, 0)`` (the
random-walk option), first 4,000 draws dropped (the package's own
plotting code drops 10%).
sp: ``sp.semiparametric_bayes('y ~ x', model='weibull', draws=36000,
burnin=4000, seed=s, baseline=False)`` (``_generate_semiparametric_bayes_seed_mc_py.py``).
Seeds 1000 + 100000 k, k = 20..39, on both sides (Octave: every
generator's state set to s).
Statistics per run: posterior mean and standard deviation of the two
regression coefficients.
Margins: |mean difference of the posterior means| < 0.1 x the
reference's mean posterior sd of that coefficient; |mean difference of
the log posterior sds| < 0.1. Two one-sided Welch tests at 5 percent;
all four must pass.
Before the design was fixed, one 2,000-iteration chain per side (seed
1000) was run to choose the chain length: the reference's random-walk
step gave an effective sample size of about 25 per 1,800 kept draws,
sp's about 250, so 40,000 iterations keep the reference's per-run
Monte Carlo error near 0.05 posterior sd. Those probes are not part of
the study.

A first run with seeds 1000 + 100000 k, k = 0..19, is void and its
numbers are not used: it seeded only rand and randn, while Octave's
wblrnd draws through rande, so each reference run simulated a different
dataset instead of reading the fixture's data (its posterior means
spread over one posterior sd across seeds). The reference runs now read
``w_data.csv`` and seed every generator, and the study was rerun with
fresh seeds.

Run (needs octave-cli on PATH with the statistics package installed):
    python tests/reference_parity/_fixtures/_generate_semiparametric_bayes_Octave.py
Environment: STATSPAI_MN_CACHE (download and work directory, default
~/.cache/statspai/mueller_norets), STATSPAI_MN_WORKERS (parallel Octave
runs for the study, default 6).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CACHE = Path(
    os.environ.get(
        "STATSPAI_MN_CACHE", Path.home() / ".cache" / "statspai" / "mueller_norets"
    )
).expanduser()
URL = "https://zenodo.org/api/records/18929290/files/replication_package.zip/content"
MD5 = "10d87257c55bc68fbedcd63053840e3d"
SEEDS = [1000 + 100000 * k for k in range(20, 40)]
NSIM, BURN = 40000, 4000
MARGINS = {"mean_over_ref_sd": 0.1, "log_sd": 0.1}
WORKERS = int(os.environ.get("STATSPAI_MN_WORKERS", "6"))

_HEAD = """pkg load statistics
addpath(getenv('MN_DIR'));
if ~isempty(getenv('STUB')), addpath(getenv('STUB')); end
% Octave keeps separate states for rand, randn, rande, randg and randp
% (wblrnd draws through rande, trnd through randg): seed all of them
seedall = @(s) cellfun(@(f) feval(f, 'state', s), {'rand', 'randn', 'rande', 'randg', 'randp'});
"""

_WEIBULL_MODEL = """seedall(135462);
[m, y, X] = fn_weibull_reg_model_and_data(250);
m.Log_prior_theta_Hessian = @(theta) -0.01*eye(3);   % the model's own prior precisions
m.Log_prior_delta_Hessian = @(delta) -25*eye(2);
"""

_EVAL = """rows = [];
for k = 1:2
  t = th{k}; d = de{k};
  ll = m.Log_p_y_given_X_theta(y, X, t);
  sg = m.s_gamma(y, X, t);
  ef = m.eff_score(y, X, t);
  lk = log(K_theta_delta(m, y, X, t, d));
  m.maxKaug = 2;
  [lp2, ~] = logLklhdPriorAugHapprox(m, y, yt, X, Xt, it, [t; d]);
  m.maxKaug = 2.001;
  [lp, ~] = logLklhdPriorAugHapprox(m, y, yt, X, Xt, it, [t; d]);
  dlmwrite(sprintf('%s_obs%d.csv', P, k), [ll' sg' ef' lk'], 'precision', '%.17g');
  rows = [rows; k, lp2, lp, m.Log_prior_theta(t), m.Log_prior_delta(d)];
end
dlmwrite([P '_lpdf.csv'], rows, 'precision', '%.17g');
"""

DET_WEIBULL = (
    _HEAD
    + _WEIBULL_MODEL
    + """P = 'w';
th = {[0.9; 1.1; log(0.55)], [1.05; 0.95; log(0.45)]};
de = {[0.10; -0.20], [-0.05; 0.15]};
dlmwrite('w_data.csv', [y' X'], 'precision', '%.17g');
seedall(7);
[~, yt, Xt, it] = AccSamplingAugModel(m, th{1}, de{1}, X);
dlmwrite('w_tilde.csv', [it' yt'], 'precision', '%.17g');
"""
    + _EVAL
    + """b = m.SPEffEstimator(y, X);
dlmwrite('w_speff.csv', b', 'precision', '%.17g');
"""
)

DET_TPART = (
    _HEAD
    + """seedall(135462);
t_partreg_model_and_data;     % reads resistant.txt from the working directory
P = 't';
t0 = theta_speff;
th = {t0, t0 + 0.01*((1:length(t0))' - 13)/13};
th{1}(end-1) = log(4.5); th{2}(end-1) = log(3.8);
de = {[0.10; -0.20; 0.05; 0.15], [0.18; -0.45; 0.10; 0.20]};
dlmwrite('t_data.csv', [y' X'], 'precision', '%.17g');
dlmwrite('t_points.csv', [th{1} th{2}], 'precision', '%.17g');
seedall(7);
[~, yt, Xt, it] = AccSamplingAugModel(m, th{1}, de{1}, X);
dlmwrite('t_tilde.csv', [it' yt'], 'precision', '%.17g');
"""
    + _EVAL
    + """dlmwrite('t_speff.csv', [theta_speff' sqrt(diag(var_gamma_speff))'], 'precision', '%.17g');
"""
)

STUB = """function [x, f] = fminsearch(fun, x0, varargin)
  % Octave's fminsearch does not finish this 26-parameter search; fminunc finds the mode
  o = optimset('TolFun', 1e-10, 'TolX', 1e-10, 'MaxIter', 2000, 'MaxFunEvals', 1e6);
  [x, f] = fminunc(fun, x0, o);
end
"""

T3_RUN = (
    _HEAD
    + _WEIBULL_MODEL
    + """D = dlmread('w_data.csv', ',');   %% the fixture's bytes, written by det_weibull.m
y = D(:, 1)'; X = D(:, 2:3)';
s = str2double(getenv('SEED'));
seedall(s);
sim = PosteriorSimulatorAug(m, y, X, %(nsim)d, 0, %(nsim)d, 0);
keep = sim(1:2, %(burn)d+1:end);
dlmwrite(sprintf('t3_%%d.csv', s), [s, mean(keep, 2)', std(keep, 0, 2)'], 'precision', '%%.17g');
"""
    % {"nsim": NSIM, "burn": BURN}
)


def _fetch() -> Path:
    CACHE.mkdir(parents=True, exist_ok=True)
    z = CACHE / "replication_package.zip"
    if not z.exists():
        req = urllib.request.Request(
            URL, headers={"User-Agent": "statspai-fixture-generator"}
        )
        with urllib.request.urlopen(req, timeout=120) as r:  # nosec B310
            z.write_bytes(r.read())
    if hashlib.md5(z.read_bytes()).hexdigest() != MD5:  # nosec B324
        sys.exit("replication_package.zip does not match the Zenodo checksum")
    src = CACHE / "x"
    if not src.exists():
        with zipfile.ZipFile(z) as f:
            f.extractall(src)
    hits = list(src.rglob("PosteriorSimulatorAug.m"))
    if len(hits) != 1:
        sys.exit("unexpected package layout")
    return hits[0].parent


def _octave(script: Path, cwd: Path, env: dict) -> None:
    full = {**os.environ, **env}
    p = subprocess.run(  # nosec B603 B607
        ["octave-cli", script.name],
        cwd=cwd,
        env=full,
        capture_output=True,
        text=True,
    )
    if p.returncode != 0:
        sys.exit(f"Octave failed on {script.name}:\n{p.stderr[-3000:]}")


def _csv(path: Path) -> np.ndarray:
    return np.loadtxt(path, delimiter=",", ndmin=2)


def _det(work: Path, mn: Path, stub: Path) -> dict:
    (work / "det_weibull.m").write_text(DET_WEIBULL, encoding="utf-8")
    (work / "det_tpart.m").write_text(DET_TPART, encoding="utf-8")
    shutil.copy(mn / "resistant.txt", work / "resistant.txt")
    _octave(work / "det_weibull.m", work, {"MN_DIR": str(mn), "STUB": ""})
    _octave(work / "det_tpart.m", work, {"MN_DIR": str(mn), "STUB": str(stub)})

    def pieces(P: str, every: int) -> dict:
        out = {}
        for k in (1, 2):
            M = _csv(work / f"{P}_obs{k}.csv")
            out[f"obs{k}"] = {
                "sums": M.sum(axis=0).tolist(),
                "rows": list(range(0, M.shape[0], every)),
                "values": M[::every].tolist(),
            }
        L = _csv(work / f"{P}_lpdf.csv")
        out["lpdf"] = {
            "maxKaug_2": L[:, 1].tolist(),
            "maxKaug_2.001": L[:, 2].tolist(),
            "log_prior_theta": L[:, 3].tolist(),
            "log_prior_delta": L[:, 4].tolist(),
        }
        T = _csv(work / f"{P}_tilde.csv")
        out["tilde_row"] = (T[:, 0].astype(int) - 1).tolist()
        out["tilde_y"] = T[:, 1].tolist()
        return out

    W = _csv(work / "w_data.csv")
    np.savetxt(
        HERE / "semiparametric_bayes_weibull_data.csv",
        np.column_stack([W[:, 0], W[:, 2]]),
        delimiter=",",
        header="y,x",
        comments="",
        fmt="%.17g",
    )
    weib = pieces("w", 1)
    weib["points_theta"] = [
        [0.9, 1.1, float(np.log(0.55))],
        [1.05, 0.95, float(np.log(0.45))],
    ]
    weib["points_delta"] = [[0.10, -0.20], [-0.05, 0.15]]
    weib["speff"] = _csv(work / "w_speff.csv")[0].tolist()

    tp = pieces("t", 50)
    tp["points_theta"] = _csv(work / "t_points.csv").T.tolist()
    tp["points_delta"] = [[0.10, -0.20, 0.05, 0.15], [0.18, -0.45, 0.10, 0.20]]
    tp["X_orth_sums"] = _csv(work / "t_data.csv")[:, 1:].sum(axis=0).tolist()
    S = _csv(work / "t_speff.csv")[0]
    tp["speff"] = S[:26].tolist()
    tp["speff_se_interest"] = S[26:].tolist()
    shutil.copy(mn / "resistant.txt", HERE / "semiparametric_bayes_resistant.csv")
    return {"weibull": weib, "t_partreg": tp}


def _t3(work: Path, mn: Path) -> list:
    (work / "t3_run.m").write_text(T3_RUN, encoding="utf-8")

    def one(s: int) -> list:
        out = work / f"t3_{s}.csv"
        if not out.exists():
            _octave(work / "t3_run.m", work, {"MN_DIR": str(mn), "SEED": str(s)})
        return _csv(out)[0].tolist()

    with ThreadPoolExecutor(WORKERS) as ex:
        rows = list(ex.map(one, SEEDS))
    return [{"seed": int(r[0]), "mean": r[1:3], "sd": r[3:5]} for r in rows]


def main() -> None:
    mn = _fetch()
    work = CACHE / "work"
    work.mkdir(exist_ok=True)
    stub = work / "stub"
    stub.mkdir(exist_ok=True)
    (stub / "fminsearch.m").write_text(STUB, encoding="utf-8")
    ver = subprocess.run(  # nosec B603 B607
        [
            "octave-cli",
            "--eval",
            "disp(version); pkg load statistics; "
            "p = pkg('list', 'statistics'); disp(p{1}.version)",
        ],
        capture_output=True,
        text=True,
    ).stdout.split()
    det = _det(work, mn, stub)
    versions = {"Octave": ver[0], "statistics": ver[-1], "package": "Zenodo 18929290"}
    det["source"] = "Mueller and Norets replication package, Zenodo 18929290, CC-BY-4.0"
    det["versions"] = versions
    (HERE / "semiparametric_bayes_Octave.json").write_text(
        json.dumps(det, indent=None) + "\n", encoding="utf-8"
    )
    rows = _t3(work, mn)
    t3 = {
        "design": {
            "seeds": SEEDS,
            "nsim": NSIM,
            "burn": BURN,
            "margins": MARGINS,
            "statistics": "posterior mean and sd of the two regression coefficients",
        },
        "versions": versions,
        "runs": rows,
    }
    (HERE / "semiparametric_bayes_seed_mc_Octave.json").write_text(
        json.dumps(t3, indent=1) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
