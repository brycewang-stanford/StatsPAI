# Verdicts on single options

One JSON file per family. `scripts/option_coverage.py --report` subtracts what is
listed here, so an option is judged once and not again in the next round.

```json
{
  "feols": {
    "ssc=...": {
      "status": "compared",
      "reference": "R fixest 0.14.0 feols(ssc = ssc(...))",
      "worst": 3e-12,
      "evidence": "tests/reference_parity/test_x.py::test_y"
    }
  }
}
```

The key is `option=value` for a choice and `option` for any other argument, spelled
as the report prints it.

| `status` | Meaning | Needs |
| --- | --- | --- |
| `compared` | same number as R or Stata, relative difference <= 1e-6 | `reference`, `worst`, `evidence` |
| `convention` | another rule by default, an argument switches to theirs | `reference`, `worst` after the switch, `switch`, `evidence` |
| `reference_numerics` | the difference is the reference's own error | `reference`, `reason`, `evidence` |
| `equals` | same number as a call that is compared itself | `reason`, `evidence` |
| `known_truth` | no program has it; checked against a known answer | `reason` (where one looked), `evidence` |
| `refused` | the function raises for it, with a hint | `evidence` |
| `stochastic` | only a random part depends on it | `reason` |
| `no_reference` | no program has it and there is no closed form | `reason` (where one looked) |
| `different` | the program has the option but computes another quantity | `reference`, `reason` |
| `not_numeric` | a column, a label, a display switch, an alias, or a word of the docstring that is not a value | `reason` |
