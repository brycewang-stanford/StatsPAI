# Causal Text — Family Guide (Experimental, v1.6 MVP)

> Causal estimation when the treatment is text — or when the treatment
> indicator was produced by an LLM.

**Learn the method.** [Chapter 35](https://brycewang-stanford.github.io/statspai-book/chapters/35-machine-made-data.html) of the free book
*Causal Inference with AI Agents*, with code in Python, Stata and R.

## When to use

- Your treatment, confounder, or outcome lives in **unstructured text**
  (reviews, complaints, statements, articles, …).
- You used an **LLM** (or any imperfect classifier) to derive a binary
  label and you want to debias the downstream coefficient.
- You want a **defensible MVP** today, not a deep neural pipeline you'll
  spend a week debugging.

## Status

**Experimental.** Two methods ship in v1.6. Text as a confounder via
topic models and text as an outcome are not covered yet; the fine-tuned
model of Veitch, Sridhar and Blei is `sp.causal_bert`. Both estimators flag themselves with
`result.diagnostics["status"] == "experimental"`.

## Functions

| Function | Treatment type | Method |
|----------|---------------|--------|
| `sp.text_treatment_effect` | Text-derived (binary or continuous) | OLS with an embedding projection as adjustment (linear version of Veitch, Sridhar and Blei) |
| `sp.llm_annotator_correct` | LLM-labelled (binary, multi-class or a continuous score) | Regression calibration on a human-coded subset |

## Decision tree

```
Treatment derived from text?
├── No, but the LABEL came from an LLM?
│   └── sp.llm_annotator_correct  ← bias correction with validation set
└── Yes, treatment is the text itself?
    └── sp.text_treatment_effect  ← embedding-projected OLS
```

## Quick start: text-as-treatment

```python
import statspai as sp
import pandas as pd

df = pd.DataFrame({
    "review_text": ["great product, will buy again", ...],
    "purchased":    [1, 0, 1, ...],   # downstream outcome
    "positive":     [1, 0, 1, ...],   # text-derived treatment
})

result = sp.text_treatment_effect(
    df,
    text_col="review_text",
    outcome="purchased",
    treatment="positive",
    n_components=20,        # hash embedder dimensionality
    embedder="hash",        # 'hash' (default), 'sbert', or callable
)

print(result.summary())
# TextTreatmentResult (experimental)
# ============================================================
#   Method            : text_treatment_effect
#   Estimand          : ATE
#   Estimate          : 0.4521
#   SE                : 0.0382
#   95% CI            : [0.3772, 0.5270]
#   Embedding dim     : 20
#   Embedder          : hash
#   Status            : experimental
```

### Embedder options

| Value | Behaviour | Dependency |
|-------|-----------|------------|
| `'hash'` (default) | Deterministic hashing-vectoriser; reproducible across runs | None |
| `'sbert'` | `sentence-transformers/all-MiniLM-L6-v2` | `pip install sentence-transformers` |
| `callable` | Your own `f(texts) -> np.ndarray` | Your responsibility |

### Caveats (text-as-treatment)

1. **Strong assumption**: all text-based confounding is captured by the
   embedding projection. The function adjusts linearly for one
   embedding. `sp.causal_bert` trains propensity and outcome heads on
   the text, as Veitch, Sridhar and Blei do.
2. **Hash embedder is coarse**: works for prototyping; switch to
   `embedder='sbert'` when you have the budget.
3. **No nonlinear outcome model**: linear OLS only. For nonlinear
   outcomes, post-process the embedding into your own DML pipeline.

## Quick start: LLM-annotator measurement-error correction

```python
import statspai as sp
import pandas as pd
import numpy as np

# 10,000 LLM-labelled rows, 500 of them also labelled by hand.
# The true coefficient is 1.
rng = np.random.default_rng(0)
n = 10_000
t_true = (rng.random(n) < 0.4).astype(int)
T_llm = pd.Series(np.where(rng.random(n) < 0.2, 1 - t_true, t_true))
y = pd.Series(1.0 * t_true + rng.normal(0, 1, n))
human = pd.Series(np.nan, index=range(n))      # NaN where not hand-labelled
checked = rng.choice(n, 500, replace=False)
human.iloc[checked] = t_true[checked]

result = sp.llm_annotator_correct(
    annotations_llm=T_llm,
    annotations_human=human,   # required
    outcome=y,
    method="auto",
)

print(result.summary())
# LLMAnnotatorResult
# ============================================================
#   Method            : llm_annotator_correct
#   Estimand          : ATE
#   N classes         : 2
#   Naive estimate    : 0.6071 (SE = 0.0218)
#   Correction factor : 0.6367
#   Corrected estimate: 0.9535 (SE = 0.0639)
#   95% CI            : [0.8282, 1.0787]
#   p-value           : 0.0000
#   N obs             : 10000
#   Validation N      : 500
#   Agreement rate    : 0.8360
#   P(T_obs=1|T=0)    : 0.1538
#   P(T_obs=0|T=1)    : 0.1829
#   SE inflation      : x1.867 (apply for validation-set-aware SE)
#   SE correction     : delta_method
#   Status            : experimental
```

### How the binary correction works

If the labelling error is unrelated to the outcome given the true label, the
coefficient on the LLM label is the true one times the gap between the two
predictive values:

```
β_obs = [P(T_true=1 | T_obs=1) - P(T_true=1 | T_obs=0)] · β_true
```

The function estimates the gap on the human-coded rows and divides by it.
With covariates the divisor is the slope of the human label on the LLM label
given the covariates. The error rates `p_01` and `p_10` are reported as
diagnostics. The simpler divisor `1 - p_01 - p_10` is right only when the LLM
label and the true label have the same variance.

`method="hausman"` is the historical name of this path.

### This is not design-based supervised learning

Egami, Hinck, Stewart and Wei (2023) propose design-based supervised learning
(DSL). It combines the LLM labels with the human labels in a doubly robust
pseudo-label that uses the known probability of each document being sampled
for human coding. It stays valid when the LLM's errors are related to the
outcome or to the covariates. `sp.llm_annotator_correct` does not do this. It
needs two assumptions that DSL avoids.

- The LLM's error is unrelated to the outcome once the true label is given.
- The human-coded rows are representative of the full sample.

If the LLM is more often wrong for high-outcome documents, the corrected
coefficient is biased.

### Caveats (LLM-annotator)

1. **Validation set size matters**: at least 30 rows with both labels;
   ideally a few hundred for stable correction.
2. **Standard errors**: the reported SE includes the sampling noise of the
   validation quantities by the delta method. `bootstrap=True` resamples
   both parts of the sample instead.
3. **If `1 - p_01 - p_10 ≤ 0`** the LLM has no information about the
   true label and the function raises `IdentificationFailure`.

## For Agents

- **Pre-conditions**:
  - `text_treatment_effect`: text/outcome/treatment columns must exist; `n_obs >= max(20, n_components+4)`.
  - `llm_annotator_correct`: ≥30 validation rows spanning both `T_human` classes.
- **Recovery on `DataInsufficient`**:
  - text version → reduce `n_components` or supply more rows.
  - annotator version → hand-label more rows.
- **Recovery on `IdentificationFailure`** (annotator): the LLM is
  effectively random; either re-prompt or hand-label the full sample.
- **Determinism**: with `embedder='hash'` and pinned `seed`, output is
  bit-for-bit reproducible.
- **No external network calls**: both methods are self-contained.

## References

- Veitch, V., Sridhar, D., & Blei, D. M. (2019). "Adapting text embeddings for causal inference." *UAI*. [arXiv:1905.12741](https://arxiv.org/abs/1905.12741).
- Egami, N., Hinck, M., Stewart, B., & Wei, H. (2023). "Using imperfect surrogates for downstream inference: Design-based supervised learning for social science applications of large language models." *NeurIPS*. [arXiv:2306.04746](https://arxiv.org/abs/2306.04746).
- Hausman, J., Abrevaya, J., & Scott-Morton, F. (1998). "Misclassification of the dependent variable in a discrete-response setting." *Journal of Econometrics*, 87, 239–269.
- Aigner, D. J. (1973). "Regression with a binary independent variable subject to errors of observation." *Journal of Econometrics*, 1(1), 49–59.
- Roberts, M. E., Stewart, B. M., & Nielsen, R. A. (2020). "Adjusting for confounding with text matching." *American Journal of Political Science*. (Not yet implemented — v1.7 roadmap.)

<!-- AGENT-BLOCK-START: text_treatment_effect -->

## For Agents

**Pre-conditions**
- data has the text/outcome/treatment columns
- n_obs >= max(20, n_components+4)

**Identifying assumptions**
- All text-derived confounding is captured by the embedding
- Treatment is conditionally exogenous given embedding+covariates
- Linear outcome in treatment (HC1 OLS)

**Failure modes → recovery**

| Symptom | Exception | Remedy | Try next |
| --- | --- | --- | --- |
| DataInsufficient: 'Need at least N rows' | `statspai.DataInsufficient` | Lower n_components or supply more data |  |
| ImportError on embedder='sbert' | `ImportError` | Install sentence-transformers: `pip install sentence-transformers` or use embedder='hash' |  |

**Alternatives (ranked)**
- `sp.regress: plain OLS without text adjustment`
- `sp.dml: double machine learning with manual text features`

**Typical minimum N**: 200

<!-- AGENT-BLOCK-END -->

<!-- AGENT-BLOCK-START: llm_annotator_correct -->

## For Agents

**Pre-conditions**
- annotations_llm is numeric (binary or multi-class)
- >=30 rows with both LLM and human labels
- Every T_human class present in validation set

**Identifying assumptions**
- Misclassification is non-differential: T_obs ⫫ y | T_true
- Validation subset is representative of the full sample
- For K>=3: every true class appears in T_human and the induced confusion matrix is non-singular

**Failure modes → recovery**

| Symptom | Exception | Remedy | Try next |
| --- | --- | --- | --- |
| DataInsufficient: 'At least 30 validation rows' | `statspai.DataInsufficient` | Hand-label more rows so that annotations_human has >=30 non-NaN entries spanning every class |  |
| IdentificationFailure: '1-p_01-p_10 <= 0' or transform matrix is near-singular | `statspai.IdentificationFailure` | Misclassification too severe — re-prompt the LLM or hand-label more |  |
| DataInsufficient: 'Bootstrap produced only N valid draws' | `statspai.DataInsufficient` | Increase n_bootstrap, or fall back to the first-order SE; resampling is too unstable when the validation set is very small |  |

**Alternatives (ranked)**
- `sp.regress with raw LLM label (biased — for comparison only)`

**Typical minimum N**: 300

<!-- AGENT-BLOCK-END -->
