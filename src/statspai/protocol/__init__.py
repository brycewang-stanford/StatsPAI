"""Study protocols: a plan that runs, a record of what ran, and a check.

:func:`analysis_protocol` drafts the plan, :func:`run_protocol` runs it
and writes every estimate to a ledger, :func:`approve_step` records a
person's decision, and :func:`verify_protocol` lets someone else check
the whole folder. See ``docs/guides/study_protocol.md``.
"""

from ._study import (
    AnalysisProtocol,
    ProtocolRun,
    analysis_protocol,
    approve_step,
    load_protocol,
    run_protocol,
)
from ._verify import ProtocolVerification, verify_protocol

__all__ = [
    "AnalysisProtocol",
    "ProtocolRun",
    "ProtocolVerification",
    "analysis_protocol",
    "approve_step",
    "load_protocol",
    "run_protocol",
    "verify_protocol",
]
