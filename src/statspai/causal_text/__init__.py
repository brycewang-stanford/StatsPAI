"""Causal inference with text data — MVP (P1-B, v1.6 experimental).

Two methods to start the family:

* :func:`text_treatment_effect` — text-as-treatment via linear
  adjustment for an embedding.  Estimates the ATE of a
  user-supplied treatment indicator while controlling for the
  confounding variation captured in the text embedding.

* :func:`llm_annotator_correct` — measurement-error correction for
  LLM-derived regressors.  Given a small validation subset where both
  LLM and human labels exist, rescale the downstream regression
  coefficient by regression calibration.  This is not the design-based
  supervised learning estimator of Egami, Hinck, Stewart & Wei (2023).

Status
------
**Experimental.**  Both estimators ship with conservative defaults and
validation-set-estimated noise parameters; consume them as a starting
point, not a final answer.  Future versions will add text-as-confounder
(Roberts-Stewart-Nielsen) and text-as-outcome (Egami et al. 2018)
methods alongside topic-model integration.

References
----------
- Veitch, V., Sridhar, D., & Blei, D. M. (2019). "Adapting text embeddings
  for causal inference."  *UAI*.  arXiv:1905.12741.
- Egami, N., Hinck, M., Stewart, B., & Wei, H. (2023). "Using
  imperfect surrogates for downstream inference: Design-based
  supervised learning for social science applications of large
  language models."  *NeurIPS*.  arXiv:2306.04746.
"""

from .llm_annotator import LLMAnnotatorResult, llm_annotator_correct
from .llm_coding import LLMClientRequired, LLMCodingResult, llm_code_responses
from .text_treatment import TextTreatmentResult, text_treatment_effect

__all__ = [
    "text_treatment_effect",
    "TextTreatmentResult",
    "llm_annotator_correct",
    "LLMAnnotatorResult",
    "llm_code_responses",
    "LLMCodingResult",
    "LLMClientRequired",
]
