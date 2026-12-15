"""Specs of the graph round: kernel independence, nonlinear discovery, SCMs
fitted to data, text and representation networks."""

from __future__ import annotations

from typing import List

from ..registry import FailureMode, FunctionSpec, ParamSpec

_DATA = ParamSpec("data", "DataFrame", True, None, "One row per unit")
_VARIABLES = ParamSpec(
    "variables", "list[str]", False, None, "Columns to use; all numeric by default"
)
_SEED = ParamSpec("seed", "int", False, 0, "Random seed")
_ALPHA = ParamSpec("alpha", "float", False, 0.05, "Significance level")
_TORCH = FailureMode(
    symptom="PyTorch is not installed",
    exception="ImportError",
    remedy="pip install statspai[neural]",
    alternative="",
)


def _network(*names: str) -> List[ParamSpec]:
    known = {
        "repr_layers": ("tuple[int]", (100, 100), "Layers of the two shared parts"),
        "private_layers": ("tuple[int]", (50, 50), "Layers of the private parts"),
        "head_layers": ("tuple[int]", (100,), "Layers of the three heads"),
        "propensity_weight": ("float", 1.0, "Weight of the propensity loss"),
        "ortho_weight": ("float", 0.01, "Penalty on representations sharing inputs"),
        "batch_size": ("int", 256, "Rows per gradient step"),
        "learning_rate": ("float", 1e-3, "Step size of Adam"),
        "weight_decay": ("float", 1e-4, "L2 penalty on the weights"),
        "dropout": ("float", 0.1, "Dropout rate"),
        "validation_fraction": ("float", 0.2, "Share held out for early stopping"),
        "early_stopping": ("bool", True, "Stop when the held-out loss stalls"),
        "patience": ("int", 20, "Epochs without progress before stopping"),
        "min_delta": ("float", 1e-4, "Smallest progress that counts"),
        "epochs": ("int", 300, "Passes over the data, at most"),
    }
    return [ParamSpec(n, known[n][0], False, known[n][1], known[n][2]) for n in names]


SPECS = [
    FunctionSpec(
        name="hsic_test",
        category="causal_discovery",
        description=(
            "Kernel test of independence (Hilbert-Schmidt independence "
            "criterion) between two or more variables or groups of variables; "
            "detects dependence of any form. R dHSIC::dhsic.test."
        ),
        params=[
            _DATA,
            ParamSpec("x", "str | list[str]", True, None, "First variable or group"),
            ParamSpec("y", "str | list[str]", True, None, "Second variable or group"),
            ParamSpec(
                "method",
                "str",
                False,
                "gamma",
                "Null distribution",
                ["gamma", "permutation", "spectral"],
            ),
            ParamSpec(
                "bandwidth",
                "str | float",
                False,
                "median",
                "Width of the Gaussian kernels: the median distance or a number",
            ),
            ParamSpec("n_perm", "int", False, 1000, "Permutations or null draws"),
            _SEED,
        ],
        returns="IndependenceTestResult",
        example='sp.hsic_test(df, "x", "y")',
        tags=["independence", "kernel", "hsic", "dhsic", "specification_test"],
        reference="gretton2007kernel, pfister2018kernel",
        assumptions=["Rows are independent and identically distributed"],
        pre_conditions=["Numeric columns", "A few thousand rows at most (n x n)"],
        failure_modes=[
            FailureMode(
                symptom="Fewer rows than the null approximation needs",
                exception="DataInsufficient",
                remedy="Use more rows, or method='permutation'.",
                alternative="",
            ),
            FailureMode(
                symptom="A text column",
                exception="MethodIncompatibility",
                remedy="Encode it as dummies and pass them as a group.",
                alternative="",
            ),
        ],
        alternatives=["kci_test", "anm"],
        typical_n_min=50,
        validation_status="validated",
        validation_notes=[
            "Statistic, bandwidth and gamma p-value equal R dHSIC 2.2 for two to "
            "four variables, groups and ties "
            "(tests/reference_parity/test_kernel_ci_parity.py).",
        ],
    ),
    FunctionSpec(
        name="kci_test",
        category="causal_discovery",
        description=(
            "Kernel test of conditional independence, x and y given z, with no "
            "linearity or normality assumption (KCI). Python causal-learn's "
            "kci; also available as ci_test='kci' in sp.pc_algorithm and "
            "sp.fci."
        ),
        params=[
            _DATA,
            ParamSpec("x", "str | list[str]", True, None, "First variable or group"),
            ParamSpec("y", "str | list[str]", True, None, "Second variable or group"),
            ParamSpec("z", "str | list[str]", False, None, "Conditioning variables"),
            ParamSpec(
                "method",
                "str",
                False,
                "gamma",
                "Null distribution",
                ["gamma", "spectral"],
            ),
            ParamSpec(
                "width",
                "str | float",
                False,
                "empirical",
                "Kernel width: a rule by sample size, the median distance or a "
                "number",
            ),
            ParamSpec("n_null", "int", False, 5000, "Draws of the spectral null"),
            _SEED,
        ],
        returns="IndependenceTestResult",
        example='sp.kci_test(df, "x", "y", ["z"])',
        tags=["conditional_independence", "kernel", "kci", "causal_discovery"],
        reference="zhang2011kernel",
        assumptions=["Rows are independent and identically distributed"],
        pre_conditions=["Numeric columns", "A few thousand rows at most (n x n)"],
        failure_modes=[
            FailureMode(
                symptom="Too many conditioning variables for the rows",
                exception="(none; power falls towards the level)",
                remedy="Condition on fewer variables or use more rows.",
                alternative="sp.pc_algorithm",
            ),
            FailureMode(
                symptom="A text column",
                exception="MethodIncompatibility",
                remedy="Encode it as dummies and pass them as a group.",
                alternative="",
            ),
        ],
        alternatives=["hsic_test", "pc_algorithm"],
        typical_n_min=100,
        validation_status="validated",
        validation_notes=[
            "Statistic and gamma p-value equal causal-learn 0.1.4.8 to 1e-7 "
            "relative (tests/reference_parity/test_kernel_ci_parity.py).",
        ],
    ),
    FunctionSpec(
        name="anm",
        category="causal_discovery",
        description=(
            "Direction between two variables from an additive-noise model: "
            "regress each on the other and ask in which direction the residual "
            "is independent of the regressor. causal-learn's ANM."
        ),
        params=[
            _DATA,
            ParamSpec("x", "str", True, None, "First variable"),
            ParamSpec("y", "str", True, None, "Second variable"),
            ParamSpec(
                "regressor",
                "str | estimator",
                False,
                "gp",
                "Regression: 'gp', 'spline', 'linear' or a scikit-learn regressor",
            ),
            ParamSpec(
                "test",
                "str",
                False,
                "hsic",
                "Independence test of the residual",
                ["hsic", "kci"],
            ),
            _ALPHA,
            ParamSpec("split", "bool", False, False, "Fit and test on halves"),
            _SEED,
        ],
        returns="ANMResult",
        example='sp.anm(df, "x", "y")',
        tags=["causal_discovery", "additive_noise", "direction", "nonlinear"],
        reference="hoyer2008nonlinear",
        assumptions=[
            "No common cause and no feedback between the two variables",
            "The noise is additive in one direction",
        ],
        pre_conditions=["Numeric columns", "A few thousand rows at most"],
        failure_modes=[
            FailureMode(
                symptom="Neither direction is rejected: a linear Gaussian pair "
                "fits both ways",
                exception="(none; direction is None)",
                remedy="The direction is not identified from these data.",
                alternative="",
            ),
            FailureMode(
                symptom="Both directions are rejected",
                exception="(none; direction is None)",
                remedy="Suspect a common cause or noise that is not additive.",
                alternative="sp.fci",
            ),
        ],
        alternatives=["resit", "lingam", "hsic_test"],
        typical_n_min=100,
        validation_status="validated",
        validation_notes=[
            "p-values of both directions equal causal-learn's ANM "
            "(tests/reference_parity/test_anm_resit_parity.py).",
        ],
    ),
    FunctionSpec(
        name="resit",
        category="causal_discovery",
        description=(
            "Causal order and graph of several variables under nonlinear "
            "additive noise: repeatedly takes as last the variable whose "
            "residual is least dependent on the others, then prunes (RESIT). "
            "Python lingam.RESIT."
        ),
        params=[
            _DATA,
            _VARIABLES,
            _ALPHA,
            ParamSpec(
                "regressor",
                "str | estimator",
                False,
                "gp",
                "Regression: 'gp', 'spline', 'linear' or a scikit-learn regressor",
            ),
            ParamSpec(
                "test",
                "str",
                False,
                "hsic",
                "Independence test of the residuals",
                ["hsic", "kci"],
            ),
        ],
        returns="RESITResult",
        example='sp.resit(df, ["a", "b", "c"])',
        tags=["causal_discovery", "additive_noise", "causal_order", "nonlinear"],
        reference="peters2014causal",
        assumptions=["No hidden common causes", "Additive, independent noise"],
        pre_conditions=["Numeric columns", "A few thousand rows at most"],
        failure_modes=[
            FailureMode(
                symptom="Linear equations with Gaussian noise",
                exception="(none; the order is arbitrary)",
                remedy="Only the equivalence class is identified.",
                alternative="sp.pc_algorithm",
            ),
            FailureMode(
                symptom="A text column",
                exception="MethodIncompatibility",
                remedy="Drop it or use a discrete method.",
                alternative="sp.pc_algorithm",
            ),
        ],
        alternatives=["anm", "lingam", "notears_mlp", "pc_algorithm"],
        typical_n_min=200,
        validation_status="validated",
        validation_notes=[
            "Causal orders equal lingam.RESIT 1.13.0 on 12 nonlinear graphs "
            "(tests/reference_parity/test_anm_resit_parity.py).",
        ],
    ),
    FunctionSpec(
        name="notears_mlp",
        category="causal_discovery",
        description=(
            "Nonlinear DAG learning by continuous optimisation: every equation "
            "is a small neural network and the graph is kept acyclic by the "
            "NOTEARS constraint. The authors' notears package and gcastle's "
            "NotearsNonlinear, without PyTorch."
        ),
        params=[
            _DATA,
            _VARIABLES,
            ParamSpec("hidden", "int", False, 10, "Units of the hidden layer"),
            ParamSpec("lambda1", "float", False, 0.01, "L1 penalty; more is sparser"),
            ParamSpec("lambda2", "float", False, 0.01, "L2 penalty"),
            ParamSpec("w_threshold", "float", False, 0.3, "Edges below are dropped"),
            ParamSpec("standardize", "bool", False, True, "Scale to unit variance"),
            ParamSpec("max_iter", "int", False, 100, "Dual steps"),
            ParamSpec("h_tol", "float", False, 1e-8, "Tolerance on acyclicity"),
            ParamSpec("rho_max", "float", False, 1e16, "Largest penalty parameter"),
            ParamSpec("seed", "int", False, 42, "Seed of the starting values"),
        ],
        returns="dict",
        example='sp.notears_mlp(df, ["a", "b", "c"])',
        tags=["causal_discovery", "dag", "notears", "neural", "nonlinear"],
        reference="zheng2020learning",
        assumptions=["No hidden common causes", "Additive noise"],
        pre_conditions=["Numeric columns", "At least 20 complete rows"],
        failure_modes=[
            FailureMode(
                symptom="An effect with no linear part, such as y = x**2, is missed",
                exception="(none; the edge is absent)",
                remedy="Lower lambda1 and lambda2 to 0.001.",
                alternative="sp.resit",
            ),
            FailureMode(
                symptom="Directions change with the units of the columns",
                exception="(none)",
                remedy="Keep standardize=True and read the skeleton.",
                alternative="sp.resit",
            ),
        ],
        alternatives=["notears", "resit", "deci", "golem"],
        typical_n_min=200,
        validation_status="validated",
        validation_notes=[
            "Objective and gradient equal the authors' PyTorch code to 1e-12; "
            "from the same start the weights agree to 2e-2 and the graphs are "
            "equal (tests/reference_parity/test_dag_learners_parity.py).",
        ],
    ),
    FunctionSpec(
        name="golem",
        category="causal_discovery",
        description=(
            "Linear DAG learning by a penalised Gaussian likelihood with soft "
            "acyclicity (GOLEM-EV and GOLEM-NV). Python gcastle's GOLEM."
        ),
        params=[
            _DATA,
            _VARIABLES,
            ParamSpec(
                "noise",
                "str",
                False,
                "equal",
                "Whether the equations share one noise variance",
                ["equal", "unequal"],
            ),
            ParamSpec(
                "lambda1",
                "float",
                False,
                None,
                "L1 penalty; 0.02 for equal and 0.002 for unequal variances",
            ),
            ParamSpec("lambda2", "float", False, 5.0, "Acyclicity penalty"),
            ParamSpec("w_threshold", "float", False, 0.3, "Edges up to it are dropped"),
            ParamSpec("standardize", "bool", False, False, "Scale to unit variance"),
            ParamSpec("max_iter", "int", False, 10000, "Iterations of the optimiser"),
        ],
        returns="dict",
        example='sp.golem(df, ["a", "b", "c"])',
        tags=["causal_discovery", "dag", "likelihood", "linear"],
        reference="ng2020role",
        assumptions=[
            "No hidden common causes",
            "Linear equations; with noise='equal', one common noise variance",
        ],
        pre_conditions=["Numeric columns in comparable units"],
        failure_modes=[
            FailureMode(
                symptom="The order follows the variances of the columns",
                exception="(none)",
                remedy="noise='equal' reads directions off the scales; use it "
                "only where one noise variance is plausible.",
                alternative="sp.lingam",
            ),
            FailureMode(
                symptom="Fewer rows than columns",
                exception="DataInsufficient",
                remedy="Use fewer columns.",
                alternative="",
            ),
        ],
        alternatives=["notears", "lingam", "ges", "pc_algorithm"],
        typical_n_min=200,
        validation_status="validated",
        validation_notes=[
            "Objective and gradient equal gcastle 1.0.4 to 1e-12; final graphs "
            "are equal at an objective no higher than its own "
            "(tests/reference_parity/test_dag_learners_parity.py).",
        ],
    ),
    FunctionSpec(
        name="deci",
        category="causal_discovery",
        description=(
            "Deep end-to-end causal inference: a nonlinear additive-noise model "
            "with a posterior probability for every edge, fitted by variational "
            "inference, and average effects averaged over the plausible "
            "graphs. Needs PyTorch. Gaussian-noise version of the method in "
            "Python causica."
        ),
        params=[
            _DATA,
            _VARIABLES,
            ParamSpec("hidden", "int", False, 32, "Units per network layer"),
            ParamSpec("sparsity", "float", False, 5.0, "Log prior odds per edge"),
            ParamSpec("rounds", "int", False, 25, "Augmented Lagrangian rounds"),
            ParamSpec("steps", "int", False, 300, "Gradient steps per round"),
            ParamSpec("batch_size", "int", False, 512, "Rows per step"),
            ParamSpec("learning_rate", "float", False, 0.005, "Step size of Adam"),
            ParamSpec("h_tol", "float", False, 1e-3, "Acyclicity at which to stop"),
            ParamSpec("n_starts", "int", False, 3, "Fits; the best is kept"),
            _SEED,
        ],
        returns="DECIResult",
        example='sp.deci(df, ["a", "b", "c"])',
        tags=["causal_discovery", "neural", "bayesian", "nonlinear", "torch"],
        reference="geffner2022deep",
        assumptions=[
            "No hidden common causes",
            "Nonlinear additive-noise equations with Gaussian noise",
        ],
        pre_conditions=["PyTorch installed", "Numeric columns"],
        failure_modes=[
            _TORCH,
            FailureMode(
                symptom="Graphs drawn from the posterior still have cycles",
                exception="ConvergenceWarning",
                remedy="Raise rounds= or steps=.",
                alternative="sp.notears_mlp",
            ),
        ],
        alternatives=["notears_mlp", "resit", "fit_scm"],
        typical_n_min=500,
        validation_status="validated",
        validation_notes=[
            "Known truth only (tests/test_neural_graph_text.py). Three-variable "
            "design with overlap: graph right in 5 of 5 draws, effect of b on c "
            "0.86 to 1.15 against 1. Four-variable design: graph right in 3 of 4 "
            "draws, effects 0.89 to 1.6 against 1.28. Gaussian noise only; not "
            "compared with causica.",
        ],
    ),
    FunctionSpec(
        name="fit_scm",
        category="dag",
        description=(
            "Estimate the equations of a structural causal model from data on a "
            "known graph, then simulate interventions, compute unit-level "
            "counterfactuals by abduction and average effects, and attribute "
            "outliers and distribution shifts to their source. Python "
            "dowhy.gcm."
        ),
        params=[
            _DATA,
            ParamSpec("dag", "DAG | str", True, None, "Graph, e.g. 'z -> x -> y'"),
            ParamSpec(
                "mechanisms",
                "dict",
                False,
                None,
                "Equation type by variable: 'empirical', 'gaussian', 'linear', "
                "'spline', 'boosting', 'logit', 'boosting-classifier' or a "
                "scikit-learn estimator",
            ),
            ParamSpec(
                "regressor",
                "str | estimator",
                False,
                "linear",
                "Default for numeric variables with parents: 'linear', 'spline', "
                "'boosting' or an estimator",
            ),
            _SEED,
        ],
        returns="FittedSCM",
        example='sp.fit_scm(df, "z -> x -> y; z -> y")',
        tags=["scm", "counterfactual", "dag", "gcm", "root_cause", "intervention"],
        reference="pearl2009causality, budhathoki2022causal, budhathoki2021why",
        assumptions=[
            "The graph is right: no missing arrow, no hidden common cause",
            "Additive, independent noise for numeric variables",
        ],
        pre_conditions=["A column for every observed node", "An acyclic graph"],
        failure_modes=[
            FailureMode(
                symptom="Two variables share an unobserved cause",
                exception="IdentificationFailure",
                remedy="Use sp.identify to find another route.",
                alternative="sp.identify",
            ),
            FailureMode(
                symptom="Counterfactual of a label downstream of the action",
                exception="IdentificationFailure",
                remedy="Use .interventional or .average_effect.",
                alternative="",
            ),
        ],
        alternatives=["SCM", "identify", "dml"],
        typical_n_min=100,
        validation_status="validated",
        validation_notes=[
            "Counterfactuals equal dowhy.gcm 0.14 to 1e-10; arrow strengths, "
            "anomaly scores and attributions agree within its Monte Carlo "
            "error (tests/reference_parity/test_fit_scm_dowhy_parity.py).",
            "Average effects and counterfactuals equal the closed form of the "
            "linear model (tests/test_fit_scm.py).",
        ],
    ),
    FunctionSpec(
        name="snet",
        category="neural_causal",
        description=(
            "Heterogeneous treatment effects with a network that separates "
            "representations for confounders, both outcomes, each outcome and "
            "the treatment (SNet). Needs PyTorch. Python catenets' SNet."
        ),
        params=[
            _DATA,
            ParamSpec("y", "str", True, None, "Outcome column"),
            ParamSpec("treat", "str", True, None, "Treatment column, 0/1"),
            ParamSpec("covariates", "list[str]", True, None, "Covariate columns"),
            *_network(
                "repr_layers",
                "private_layers",
                "head_layers",
                "propensity_weight",
                "ortho_weight",
                "epochs",
                "batch_size",
                "learning_rate",
                "weight_decay",
                "dropout",
                "validation_fraction",
                "early_stopping",
                "patience",
                "min_delta",
            ),
            ParamSpec(
                "n_bootstrap",
                "int",
                False,
                500,
                "Draws of the plug-in dispersion, which is not a standard error",
            ),
            ParamSpec(
                "refit_bootstrap",
                "int",
                False,
                0,
                "Refits for a standard error that is one; 0 or at least 5",
            ),
            ParamSpec("alpha", "float", False, 0.05, "1 - confidence level"),
            ParamSpec("seed", "int", False, 42, "Random seed"),
        ],
        returns="CausalResult",
        example='sp.snet(df, "y", "d", ["x1", "x2"])',
        tags=["cate", "neural", "representation", "torch", "heterogeneity"],
        reference="curth2021nonparametric",
        assumptions=["Unconfoundedness given the covariates", "Overlap"],
        pre_conditions=["PyTorch installed", "Binary 0/1 treatment"],
        failure_modes=[
            _TORCH,
            FailureMode(
                symptom="Plug-in dispersion read as a standard error",
                exception="(none; model_info['se_valid_for_ate'] is False)",
                remedy="Set refit_bootstrap=20 or more.",
                alternative="sp.dml",
            ),
        ],
        alternatives=["tarnet", "dragonnet", "causal_forest", "metalearner"],
        typical_n_min=500,
        validation_status="validated",
        validation_notes=[
            "At equal weights the outcomes, propensity, penalty and loss equal "
            "catenets 0.2.4 (tests/reference_parity/test_snet_parity.py).",
            "Recovers a known effect function (tests/test_neural_graph_text.py).",
        ],
    ),
    FunctionSpec(
        name="causal_bert",
        category="causal_text",
        description=(
            "Average treatment effect when text carries the confounding: a "
            "document encoder fine-tuned under joint propensity and outcome "
            "heads, or heads on fixed embeddings, cross-fitted with a doubly "
            "robust score (CausalBERT). Needs PyTorch; the encoder is the "
            "user's."
        ),
        params=[
            _DATA,
            ParamSpec("y", "str", True, None, "Outcome column"),
            ParamSpec("treat", "str", True, None, "Treatment column, 0/1"),
            ParamSpec("text", "str", False, None, "Column with the documents"),
            ParamSpec("covariates", "list[str]", False, None, "Numeric covariates"),
            ParamSpec(
                "embeddings",
                "array | list[str] | callable",
                False,
                None,
                "Fixed document vectors; give this or encoder",
            ),
            ParamSpec(
                "encoder",
                "torch.nn.Module",
                False,
                None,
                "Document encoder to fine-tune, e.g. a Hugging Face model",
            ),
            ParamSpec(
                "tokenizer", "callable", False, None, "Texts to padded token ids"
            ),
            ParamSpec(
                "mlm",
                "dict",
                False,
                None,
                "Masked-language-model loss: mask_id, vocab_size, pad_id, weight",
            ),
            ParamSpec("estimand", "str", False, "ATE", "Target effect", ["ATE", "ATT"]),
            ParamSpec("n_folds", "int", False, 5, "Cross-fitting folds"),
            ParamSpec("hidden", "int", False, 32, "Width of the heads"),
            ParamSpec("propensity_weight", "float", False, 1.0, "Propensity loss"),
            ParamSpec("epochs", "int", False, 30, "Passes over the data, at most"),
            ParamSpec("batch_size", "int", False, 64, "Documents per step"),
            ParamSpec("learning_rate", "float", False, 1e-3, "Step size, heads"),
            ParamSpec(
                "encoder_learning_rate", "float", False, 2e-5, "Step size, encoder"
            ),
            ParamSpec("weight_decay", "float", False, 0.01, "Weight decay of AdamW"),
            ParamSpec(
                "validation_fraction", "float", False, 0.2, "Share used to stop early"
            ),
            ParamSpec("patience", "int", False, 5, "Epochs without progress"),
            ParamSpec("trim", "float", False, 0.01, "Bounds of the propensity"),
            ParamSpec("alpha", "float", False, 0.05, "1 - confidence level"),
            _SEED,
        ],
        returns="CausalResult",
        example='sp.causal_bert(df, "y", "d", "text", embeddings=embed)',
        tags=["text", "embeddings", "bert", "neural", "torch", "aipw"],
        reference="veitch2019adapting",
        assumptions=[
            "The text and covariates carry all the confounding",
            "Overlap: no document settles its own treatment",
        ],
        pre_conditions=["PyTorch installed", "Text written before the treatment"],
        failure_modes=[
            _TORCH,
            FailureMode(
                symptom="Propensities pile up at the trimming bounds",
                exception="(none; model_info['n_trimmed'])",
                remedy="Remove text that names or follows the treatment.",
                alternative="",
            ),
        ],
        alternatives=["text_treatment_effect", "dml", "aipw"],
        typical_n_min=500,
        validation_status="validated",
        validation_notes=[
            "Known truth with fixed embeddings and with a small transformer "
            "trained from scratch (tests/test_neural_graph_text.py); a "
            "pretrained bert-tiny took a raw contrast of 1.99 to 1.04 (truth 1) "
            "outside the test suite. Residual bias about 0.06 of 0.96 and "
            "undercoverage in simulation (see Notes). Not compared with the "
            "authors' TensorFlow code; no full-size BERT run.",
        ],
    ),
]

_KCI = "tests/reference_parity/test_kernel_ci_parity.py"
_ANM = "tests/reference_parity/test_anm_resit_parity.py"
_DAG = "tests/reference_parity/test_dag_learners_parity.py"
_NET = "tests/test_neural_graph_text.py"
EVIDENCE = {
    "hsic_test": [_KCI, "tests/test_kernel_independence.py"],
    "kci_test": [_KCI, "tests/test_kernel_independence.py"],
    "anm": [_ANM, "tests/test_anm_resit.py"],
    "resit": [_ANM, "tests/test_anm_resit.py"],
    "notears_mlp": [_DAG, "tests/test_dag_learners.py"],
    "golem": [_DAG, "tests/test_dag_learners.py"],
    "deci": [_NET],
    "fit_scm": [
        "tests/reference_parity/test_fit_scm_dowhy_parity.py",
        "tests/test_fit_scm.py",
    ],
    "snet": ["tests/reference_parity/test_snet_parity.py", _NET],
    "causal_bert": [_NET],
}
