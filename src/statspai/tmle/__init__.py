"""
Targeted Maximum Likelihood Estimation (TMLE) with Super Learner.

TMLE is a doubly robust, semiparametrically efficient estimator for
causal effects that combines initial outcome regression with a targeted
bias-correction step using the propensity score.

Components
----------
- **TMLE** : Full TMLE estimator for ATE/ATT with targeting step
- **SuperLearner** : Ensemble learner for nuisance parameter estimation

References
----------
van der Laan, M. J. & Rose, S. (2011).
Targeted Learning: Causal Inference for Observational and Experimental Data.
Springer Series in Statistics. [@vanderlaan2011targeted]

van der Laan, M. J., Polley, E. C., & Hubbard, A. E. (2007).
Super Learner. Statistical Applications in Genetics and Molecular Biology, 6(1). [@vanderlaan2007super]
"""

from ._sl_tools import LearnerScreener, sl_importance, sl_screener
from .collaborative import ctmle
from .cv_schemes import CVFolds, cv_folds
from .density import ConditionalDensity, conditional_density
from .hal_tmle import HALClassifier, HALRegressor, hal_tmle
from .lmtp import lmtp
from .ltmle import LTMLEResult, ltmle
from .ltmle_msm import LTMLEMSMResult, ltmle_msm
from .ltmle_survival import LTMLESurvivalResult, ltmle_survival
from .optimal_rule import OptimalRuleResult, optimal_rule
from .shift import tmle_shift
from .super_learner import SuperLearner, super_learner
from .survival_curves import survival_tmle
from .tmle import TMLE, tmle

__all__ = [
    "tmle",
    "TMLE",
    "super_learner",
    "SuperLearner",
    "ltmle",
    "ltmle_msm",
    "LTMLEMSMResult",
    "lmtp",
    "LTMLEResult",
    "ltmle_survival",
    "LTMLESurvivalResult",
    "hal_tmle",
    "ctmle",
    "HALRegressor",
    "HALClassifier",
    "optimal_rule",
    "OptimalRuleResult",
    "tmle_shift",
    "conditional_density",
    "ConditionalDensity",
    "survival_tmle",
    "cv_folds",
    "CVFolds",
    "sl_screener",
    "sl_importance",
    "LearnerScreener",
]
