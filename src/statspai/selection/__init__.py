"""
Variable selection tools.

- ``stepwise``: Stepwise regression with AIC/BIC/p-value criteria
- ``lasso_select``: LASSO-based variable selection with coordinate descent
- ``best_subset``: exact best-subset selection by branch and bound
- ``glmnet``: lasso / ridge / elastic net with the conventions of R
  ``glmnet`` (penalty path, penalty factors, ``lambda.min`` / ``lambda.1se``)
- ``shrinkage``: ridge / lasso / principal-components prediction, tuned by
  cross-validation
- ``pls``: partial least squares regression of one outcome
- ``cv_error``: leave-one-out / k-fold cross-validated MSE of a regression
"""

from .best_subset import best_subset
from .cv_error import CVErrorResult, cv_error
from .elastic_net import GlmnetResult, glmnet
from .pls import PLSResult, pls
from .shrinkage import ShrinkageResult, shrinkage
from .stepwise import SelectionResult, lasso_select, stepwise

__all__ = [
    "stepwise",
    "lasso_select",
    "best_subset",
    "SelectionResult",
    "shrinkage",
    "glmnet",
    "GlmnetResult",
    "ShrinkageResult",
    "pls",
    "PLSResult",
    "cv_error",
    "CVErrorResult",
]
