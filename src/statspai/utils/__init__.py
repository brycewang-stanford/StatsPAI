"""
Utility functions for StatsPAI.

Provides Stata-style data manipulation tools:
- Variable labels (label_var, get_label)
- Pairwise correlation with stars (pwcorr)
- Winsorization (winsor)
"""

from .collapse import collapse
from .data_tools import pwcorr, winsor
from .dgp import (
    dgp_bartik,
    dgp_bunching,
    dgp_cluster_rct,
    dgp_did,
    dgp_iv,
    dgp_observational,
    dgp_panel,
    dgp_rct,
    dgp_rd,
    dgp_rd_2d,
    dgp_rd_hte,
    dgp_rd_kink,
    dgp_rd_multi,
    dgp_rdit,
    dgp_synth,
)
from .ecdf import ecdf
from .egen import (
    egen,
    outlier_indicator,
    rank,
    rowcount,
    rowmax,
    rowmean,
    rowmin,
    rowsd,
    rowtotal,
)
from .io import read_data, write_data
from .ipolate import ipolate
from .iv_helpers import scalar_iv_projection
from .labels import (
    decode,
    describe,
    get_label,
    get_labels,
    label_values,
    label_var,
    label_vars,
)
from .reshape import reshape
from .tsops import diff, get_xtset, lag, lead, xtset

__all__ = [
    "label_var",
    "label_vars",
    "label_values",
    "decode",
    "get_label",
    "get_labels",
    "describe",
    "pwcorr",
    "ecdf",
    "winsor",
    "ipolate",
    "xtset",
    "get_xtset",
    "lag",
    "lead",
    "diff",
    "reshape",
    "collapse",
    "egen",
    "rowmean",
    "rowtotal",
    "rowmax",
    "rowmin",
    "rowsd",
    "rowcount",
    "rank",
    "outlier_indicator",
    "read_data",
    "write_data",
    "scalar_iv_projection",
    # Data Generating Processes
    "dgp_did",
    "dgp_rd",
    "dgp_rd_kink",
    "dgp_rd_multi",
    "dgp_rd_hte",
    "dgp_rd_2d",
    "dgp_rdit",
    "dgp_iv",
    "dgp_rct",
    "dgp_panel",
    "dgp_observational",
    "dgp_cluster_rct",
    "dgp_bunching",
    "dgp_synth",
    "dgp_bartik",
]
