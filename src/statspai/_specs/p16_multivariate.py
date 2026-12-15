"""Specs: copulas, robust covariance and the skew-t."""

from __future__ import annotations

from typing import Dict, List

from ..registry import FailureMode, FunctionSpec, ParamSpec

SPECS = [
    FunctionSpec(
        name="copula",
        category="multivariate",
        description=(
            "Copula with given parameters (Gaussian, t, Clayton, Gumbel, "
            "Frank, Joe, their survival versions and mixtures, two or more "
            "dimensions): pdf, cdf, conditional distribution, random "
            "numbers, Kendall's tau, Spearman's rho and tail dependence. R "
            "copula, fCopulae, QRM."
        ),
        params=[
            ParamSpec(
                "family",
                "str | list[str]",
                True,
                None,
                "Copula family; a list builds a mixture",
                ["gaussian", "t", "clayton", "gumbel", "frank", "joe"],
            ),
            ParamSpec(
                "theta",
                "float | list",
                False,
                None,
                "Archimedean parameter: Clayton > 0, Gumbel and Joe >= 1, Frank"
                " any value",
            ),
            ParamSpec(
                "corr",
                "float | array",
                False,
                None,
                "Correlation (matrix) of a Gaussian or t copula",
            ),
            ParamSpec(
                "dof", "float", False, None, "Degrees of freedom of the t copula"
            ),
            ParamSpec(
                "tau", "float", False, None, "Kendall's tau in place of theta or corr"
            ),
            ParamSpec("dim", "int", False, 2, "Number of variables"),
            ParamSpec(
                "survival",
                "bool",
                False,
                False,
                "The distribution of 1 - U, which swaps the tails",
            ),
            ParamSpec(
                "weights",
                "list",
                False,
                None,
                "Mixture weights, rescaled to sum to one",
            ),
        ],
        returns="CopulaModel",
        example='sp.copula("clayton", 2.0).rvs(1000, seed=0)',
        tags=["copula", "dependence", "tail dependence", "simulation", "finance"],
        reference="nelsen2006introduction; demarta2005copula",
        assumptions=[
            "One Archimedean parameter means the same dependence for every " "pair"
        ],
        pre_conditions=[
            "A parameter in the family's range, or tau=",
            "A positive definite correlation matrix",
        ],
        failure_modes=[
            FailureMode(
                symptom="The parameter is outside the family's range",
                exception="statspai.MethodIncompatibility",
                remedy=(
                    "Check the range in the message; a negative dependence needs "
                    "Gaussian, t or Frank."
                ),
                alternative="",
            ),
            FailureMode(
                symptom="The correlation matrix is not positive definite",
                exception="statspai.MethodIncompatibility",
                remedy=(
                    "Project it to the nearest correlation matrix or estimate it "
                    "with sp.copula_fit."
                ),
                alternative="sp.copula_fit",
            ),
        ],
        alternatives=["copula_fit", "tail_dependence"],
        validation_status="validated",
        validation_notes=[
            (
                "tests/reference_parity/test_copula_parity.py: densities, "
                "distribution functions, Kendall's tau and tail coefficients of"
                " the six families against R copula"
            ),
            (
                "tests/test_copulas.py: the density is the derivative of the "
                "distribution function, closed forms, tau by its definition"
            ),
        ],
    ),
    FunctionSpec(
        name="copula_fit",
        category="multivariate",
        description=(
            "Fits a copula to data: maximum pseudo-likelihood on ranks, "
            "maximum likelihood, inference functions for margins, inversion"
            " of Kendall's tau or Spearman's rho; standard errors that "
            "allow for the estimated margins, AIC, tail dependence. "
            "Gaussian, t, Clayton, Gumbel, Frank, Joe, survival versions "
            "and mixtures. R copula fitCopula, QRM fit.gausscopula / "
            "fit.tcopula."
        ),
        params=[
            ParamSpec(
                "data",
                "DataFrame | array",
                True,
                None,
                "One column per variable; values in (0, 1) for method='ml'",
            ),
            ParamSpec(
                "family",
                "str | list[str]",
                False,
                "gaussian",
                "Copula family; a list fits a mixture",
                ["gaussian", "t", "clayton", "gumbel", "frank", "joe"],
            ),
            ParamSpec(
                "method",
                "str",
                False,
                "mpl",
                "mpl: ranks; ml: known margins; ifm: parametric margins first; "
                "itau / irho: moment inversion",
                ["mpl", "ml", "ifm", "itau", "irho"],
            ),
            ParamSpec(
                "corr",
                "str",
                False,
                "unstructured",
                "One correlation per pair, or one for all (Gaussian, t)",
                ["unstructured", "exchangeable"],
            ),
            ParamSpec(
                "dof",
                "float",
                False,
                None,
                "Hold the degrees of freedom of the t copula",
            ),
            ParamSpec(
                "margins",
                "str | list[str]",
                False,
                None,
                "With method='ifm': dist of sp.fit_distribution, one or one per"
                " variable",
            ),
            ParamSpec(
                "survival",
                "bool",
                False,
                False,
                "Fit the survival (180 degrees rotated) copula",
            ),
            ParamSpec("alpha", "float", False, 0.05, "Level of the intervals"),
        ],
        returns="CopulaFitResult",
        example='sp.copula_fit(returns, family="t", method="mpl")',
        tags=[
            "copula",
            "dependence",
            "pseudo-likelihood",
            "tail dependence",
            "finance",
        ],
        reference="genest1995semiparametric; joe2005asymptotic",
        assumptions=[
            (
                "Rows are independent and identically distributed; filter "
                "volatility clustering first (sp.garch residuals)"
            ),
            "The copula family is correct",
            "Continuous margins (no ties) for the rank-based methods",
        ],
        pre_conditions=[
            "At least two columns without missing values",
            "method='ml' needs values strictly inside (0, 1)",
        ],
        failure_modes=[
            FailureMode(
                symptom="method='ml' with data that are not uniform",
                exception="statspai.MethodIncompatibility",
                remedy="Use method='mpl' or transform with sp.pseudo_observations.",
                alternative="sp.pseudo_observations",
            ),
            FailureMode(
                symptom=(
                    "Negative dependence, with a family that only describes "
                    "positive dependence (Gumbel, Joe, Clayton)"
                ),
                exception="statspai.MethodIncompatibility",
                remedy=(
                    "Use family='gaussian', 't' or 'frank', or reflect one " "variable."
                ),
                alternative="",
            ),
        ],
        alternatives=["copula", "tail_dependence", "pseudo_observations"],
        typical_n_min=100,
        validation_status="validated",
        validation_notes=[
            (
                "tests/reference_parity/test_copula_parity.py: estimates and "
                "log likelihoods of R fitCopula (mpl for six families, ml, "
                "itau, a mixture) and QRM fit.tcopula; standard errors equal "
                "for ml, within 2 percent for itau, and another consistent "
                "estimator than R's for mpl"
            ),
            (
                "tests/test_copulas.py: simulated sampling variance of the "
                "rank-based standard errors, mixtures"
            ),
        ],
    ),
    FunctionSpec(
        name="pseudo_observations",
        category="multivariate",
        description=(
            "Pseudo-observations: ranks of every column divided by n + 1, "
            "uniforms that keep only the dependence. R copula pobs."
        ),
        params=[
            ParamSpec(
                "data", "DataFrame | array", True, None, "One column per variable"
            ),
            ParamSpec(
                "ties",
                "str",
                False,
                "average",
                "Rank of equal values",
                ["average", "max", "min", "first"],
            ),
        ],
        returns="DataFrame",
        example="sp.pseudo_observations(returns)",
        tags=["copula", "ranks", "dependence"],
        reference="genest1995semiparametric",
        assumptions=["Continuous variables; with many ties the ranks are not uniform"],
        pre_conditions=["No missing values", "At least two rows"],
        failure_modes=[
            FailureMode(
                symptom="Missing values in a column",
                exception="statspai.DataInsufficient",
                remedy="Drop the incomplete rows first.",
                alternative="",
            ),
            FailureMode(
                symptom="A column is not numeric",
                exception="statspai.MethodIncompatibility",
                remedy="Encode or drop it.",
                alternative="",
            ),
        ],
        alternatives=["copula_fit"],
        typical_n_min=20,
        validation_status="validated",
        validation_notes=[
            (
                "tests/test_copulas.py: the ranks divided by n + 1, and the fit"
                " does not change under increasing transformations"
            )
        ],
    ),
    FunctionSpec(
        name="tail_dependence",
        category="multivariate",
        description=(
            "Matrix of nonparametric lower or upper tail-dependence "
            "coefficients from ranks: the empirical tail copula or the "
            "stable tail-dependence function. R FRAPO tdc (EmpTC, EVT)."
        ),
        params=[
            ParamSpec(
                "data",
                "DataFrame | array",
                True,
                None,
                "One column per variable, at least two",
            ),
            ParamSpec("tail", "str", False, "lower", "Which tail", ["lower", "upper"]),
            ParamSpec(
                "method",
                "str",
                False,
                "empirical",
                "Empirical tail copula or stable tail-dependence function",
                ["empirical", "stable"],
            ),
            ParamSpec(
                "k",
                "int",
                False,
                None,
                "Observations that form the tail; default floor(sqrt(T))",
            ),
        ],
        returns="DataFrame",
        example='sp.tail_dependence(returns, tail="lower")',
        tags=["copula", "tail dependence", "extremes", "finance"],
        reference="schmidt2006nonparametric",
        assumptions=[
            "Rows are independent and identically distributed",
            ("k is small relative to the sample and still large enough to " "average"),
        ],
        pre_conditions=["No missing values", "1 <= k <= T"],
        failure_modes=[
            FailureMode(
                symptom="k is not between 1 and T",
                exception="statspai.MethodIncompatibility",
                remedy="Pass a k near sqrt(T).",
                alternative="",
            ),
            FailureMode(
                symptom="The estimate jumps as k changes (too few tail observations)",
                exception="",
                remedy="Plot it against k, or fit a parametric copula.",
                alternative="sp.copula_fit",
            ),
        ],
        alternatives=["copula_fit", "portfolio_optimize"],
        typical_n_min=200,
        validation_status="validated",
        validation_notes=[
            (
                "tests/reference_parity/test_portfolio_parity.py: FRAPO tdc, "
                "method EmpTC for the lower and EVT for the upper tail"
            ),
            (
                "tests/test_copulas.py: the known coefficient of a simulated "
                "Clayton copula"
            ),
        ],
    ),
    FunctionSpec(
        name="robust_cov",
        category="multivariate",
        description=(
            "Robust location and covariance matrix with robust distances "
            "and outlier flags: FAST-MCD, minimum volume ellipsoid, OGK, S,"
            " MM, constrained M (Rocke), multivariate-t M and Stahel-Donoho"
            " estimators. R robustbase covMcd / covOGK, rrcov CovMve / "
            "CovSest / CovMMest / CovMest / CovSde, MASS cov.rob."
        ),
        params=[
            ParamSpec(
                "data",
                "DataFrame | array",
                True,
                None,
                "One column per variable; missing values raise",
            ),
            ParamSpec(
                "method",
                "str",
                False,
                "mcd",
                "Estimator; mcd is the usual default, ogk the fast one for many"
                " variables",
                ["mcd", "mve", "ogk", "s", "mm", "m", "t", "sde"],
            ),
            ParamSpec(
                "coverage",
                "float",
                False,
                0.5,
                "Share of rows mcd and mve fit, 0.5 (most robust) to 1",
            ),
            ParamSpec(
                "reweight",
                "bool",
                False,
                True,
                "Report the reweighted estimate of mcd, mve and ogk",
            ),
            ParamSpec(
                "small_sample",
                "bool",
                False,
                True,
                "Finite-sample corrections of the MCD",
            ),
            ParamSpec(
                "breakdown",
                "float",
                False,
                None,
                "Breakdown point of s, mm (0.5) and m (0.45)",
            ),
            ParamSpec(
                "efficiency",
                "float",
                False,
                0.95,
                "Efficiency of mm at the normal distribution",
            ),
            ParamSpec(
                "efficiency_of",
                "str",
                False,
                "shape",
                "What the efficiency refers to",
                ["shape", "location"],
            ),
            ParamSpec("dof", "float", False, 5.0, "Degrees of freedom of method='t'"),
            ParamSpec(
                "n_resample",
                "int",
                False,
                500,
                "Random starting subsets or projection directions",
            ),
            ParamSpec("n_iter", "int", False, 2, "Orthogonalisation steps of ogk"),
            ParamSpec("seed", "int", False, 0, "Seed of the subset search"),
        ],
        returns="RobustCovResult",
        example='sp.robust_cov(df[["x1", "x2", "x3"]], method="mcd").outliers',
        tags=["robust", "covariance", "outliers", "mcd", "mahalanobis", "multivariate"],
        reference=(
            "rousseeuw1999fast; rousseeuw1985multivariate; "
            "maronna2002robust; davies1987asymptotic"
        ),
        assumptions=[
            (
                "The bulk of the rows follows an elliptical distribution; "
                "scales are made consistent at the normal"
            ),
            "Fewer outlying rows than the breakdown point allows",
        ],
        pre_conditions=[
            "More than twice as many rows as variables",
            "No missing values",
        ],
        failure_modes=[
            FailureMode(
                symptom="A column is constant",
                exception="statspai.IdentificationFailure",
                remedy="Drop it.",
                alternative="",
            ),
            FailureMode(
                symptom="A large share of the rows is flagged as outlying",
                exception="UserWarning",
                remedy=(
                    "The estimate describes the largest homogeneous group; look for"
                    " several groups."
                ),
                alternative="",
            ),
            FailureMode(
                symptom="Too few rows for the number of variables",
                exception="statspai.DataInsufficient",
                remedy="Use fewer variables or a regularised covariance matrix.",
                alternative="sp.robust_cov(method='ogk')",
            ),
        ],
        alternatives=["pca", "factor", "portfolio_optimize"],
        typical_n_min=50,
        validation_status="validated",
        validation_notes=[
            (
                "tests/reference_parity/test_robust_scatter_parity.py: "
                "robustbase covMcd (two coverages) and covOGK, rrcov CovSest, "
                "CovMMest and CovMest, MASS cov.trob on one bivariate sample; "
                "mve and sde have no R comparison there"
            ),
            (
                "tests/test_robust_cov.py: the MCD and MVE against exhaustive "
                "search, consistency, contamination, affine equivariance"
            ),
        ],
    ),
    FunctionSpec(
        name="skew_t",
        category="multivariate",
        description=(
            "Multivariate skew-t (Azzalini-Capitanio) or skew-normal "
            "distribution with given location, scale, slant and degrees of "
            "freedom: pdf, cdf, quantiles, random numbers, moments and the "
            "law of linear combinations. R sn dmst / rmst / dmsn, dst."
        ),
        params=[
            ParamSpec(
                "location",
                "float | array",
                True,
                None,
                "Location vector xi; not the mean unless slant is zero",
            ),
            ParamSpec(
                "scale",
                "float | array",
                True,
                None,
                "Positive definite scale matrix Omega; omega**2 in one " "dimension",
            ),
            ParamSpec(
                "slant",
                "float | array",
                False,
                0.0,
                "Slant vector alpha; zero gives the symmetric multivariate t",
            ),
            ParamSpec(
                "dof",
                "float",
                False,
                float("inf"),
                "Degrees of freedom; infinite gives the skew-normal",
            ),
        ],
        returns="SkewTModel",
        example=(
            "sp.skew_t([0, 0], [[1, 0.3], [0.3, 2]], slant=[2, -1], "
            "dof=5).rvs(1000, seed=0)"
        ),
        tags=["distribution", "multivariate", "skewness", "fat tails", "finance"],
        reference="azzalini2003distributions",
        assumptions=["One degrees-of-freedom parameter for all variables"],
        pre_conditions=["A symmetric positive definite scale matrix", "dof > 0"],
        failure_modes=[
            FailureMode(
                symptom="The scale matrix is not positive definite",
                exception="statspai.MethodIncompatibility",
                remedy="Check its eigenvalues.",
                alternative="",
            ),
            FailureMode(
                symptom="ppf of a multivariate law",
                exception="statspai.MethodIncompatibility",
                remedy="Take a margin or a linear combination first with .affine().",
                alternative="",
            ),
        ],
        alternatives=["skew_t_fit", "copula"],
        validation_status="validated",
        validation_notes=[
            (
                "tests/reference_parity/test_robust_scatter_parity.py: "
                "densities, distribution functions, quantiles, moments and "
                "linear combinations of R sn"
            ),
            ("tests/test_robust_cov.py: integrals, margins, special cases, " "draws"),
        ],
    ),
    FunctionSpec(
        name="skew_t_fit",
        category="multivariate",
        description=(
            "Maximum-likelihood fit of a multivariate skew-t, skew-normal "
            "or multivariate t distribution, with the log likelihood, AIC /"
            " BIC and the fitted model for simulation. R sn selm.fit / "
            "mst.mple, fMultivar mvFit."
        ),
        params=[
            ParamSpec(
                "data",
                "DataFrame | array",
                True,
                None,
                "One row per observation; missing values raise",
            ),
            ParamSpec(
                "family",
                "str",
                False,
                "skew_t",
                "Distribution: skew_normal has infinite dof, t has no slant",
                ["skew_t", "skew_normal", "t"],
            ),
            ParamSpec(
                "dof", "float", False, None, "Hold the degrees of freedom at this value"
            ),
        ],
        returns="SkewTFitResult",
        example='sp.skew_t_fit(returns, family="skew_t")',
        tags=[
            "distribution",
            "multivariate",
            "skewness",
            "fat tails",
            "mle",
            "finance",
        ],
        reference="azzalini2003distributions",
        assumptions=["Rows are independent and identically distributed"],
        pre_conditions=["More rows than parameters", "No missing values"],
        failure_modes=[
            FailureMode(
                symptom="The slant diverges (every row on one side of a direction)",
                exception="UserWarning",
                remedy="Report the boundary solution or fit the symmetric t.",
                alternative="sp.skew_t_fit(family='t')",
            ),
            FailureMode(
                symptom="A column is constant or a linear combination of the others",
                exception="statspai.DataInsufficient",
                remedy="Drop it.",
                alternative="",
            ),
        ],
        alternatives=["skew_t", "copula_fit", "fit_distribution"],
        typical_n_min=100,
        validation_status="validated",
        validation_notes=[
            (
                "tests/reference_parity/test_robust_scatter_parity.py: "
                "estimates, standard errors and log likelihoods of R sn selm "
                "(skew_t, skew_normal)"
            ),
            "tests/test_robust_cov.py: recovery from simulated data",
        ],
    ),
]

EVIDENCE: Dict[str, List[str]] = {
    "copula": ["tests/reference_parity/test_copula_parity.py", "tests/test_copulas.py"],
    "copula_fit": [
        "tests/reference_parity/test_copula_parity.py",
        "tests/test_copulas.py",
    ],
    "pseudo_observations": ["tests/test_copulas.py"],
    "tail_dependence": [
        "tests/reference_parity/test_portfolio_parity.py",
        "tests/test_copulas.py",
    ],
    "robust_cov": [
        "tests/reference_parity/test_robust_scatter_parity.py",
        "tests/test_robust_cov.py",
    ],
    "skew_t": [
        "tests/reference_parity/test_robust_scatter_parity.py",
        "tests/test_robust_cov.py",
    ],
    "skew_t_fit": [
        "tests/reference_parity/test_robust_scatter_parity.py",
        "tests/test_robust_cov.py",
    ],
}
