# Data from other textbooks

Many examples worth teaching already have a home. Wooldridge's data sit in
the Python package `wooldridge`, the data of *The Effect* and *The Mixtape*
in `causaldata`, and thousands of R package datasets in the Rdatasets
mirror. `sp.load_dataset` reaches all three with one name, and records
where each frame came from.

StatsPAI ships none of these files and depends on neither package. Install
the one you use:

```bash
pip install wooldridge causaldata
```

## Names

| Name | Source | Network |
| --- | --- | --- |
| `"wooldridge:wage1"` | Python package `wooldridge` | No |
| `"causaldata:castle"` | Python package `causaldata` | No |
| `"rdatasets:AER/CPS1985"` | Rdatasets mirror, through statsmodels | First call only |

```python
import statspai as sp

wage1 = sp.load_dataset("wooldridge:wage1")
wage1.shape
# (526, 24)

sp.datasets.list_external("wooldridge")[:3]
# ['401k', '401ksubs', 'admnrev']
```

Rdatasets has no offline index. Browse
[its catalogue](https://vincentarelbundock.github.io/Rdatasets/articles/data.html)
and use `rdatasets:<package>/<item>`. The first call downloads the CSV into
the StatsPAI data directory (`$STATSPAI_DATA_DIR`, otherwise the user
cache) and later calls read it from there.

## Provenance

Every frame carries its source in `df.attrs`:

| Key | Meaning |
| --- | --- |
| `dataset` | The name you asked for |
| `provider`, `provider_package`, `provider_version` | Which package delivered it, and which version |
| `provider_licence` | The licence the package declares |
| `origin` | Where to read about the data |
| `bib_key` | Key in StatsPAI's `paper.bib` for the source book (`wooldridge2020introductory` for `wooldridge:`; `None` where a provider mixes many sources) |
| `sha256` | SHA-256 of the frame's content, column names included |

The licence a package declares covers its code. Copyright in the data stays
with the original source, usually the textbook's publisher or the authors
of the study. Check it before you redistribute a file.

## Pinning the copy a chapter was written on

Upstream copies change. A data package fixes a typo, or Rdatasets updates a
CSV, and a printed number no longer reproduces. Pass the hash you saw when
you wrote the text:

```python
wage1 = sp.load_dataset("wooldridge:wage1", sha256="b6d9962f945f")
```

Twelve leading hex characters are enough. If the data differ, the call
raises `DataInsufficient` with both hashes, so the change is visible
instead of silently moving an estimate. The hash above is for `wooldridge`
0.5.0. `sha256=` works for StatsPAI's own datasets too.

The hash is taken from the loaded frame, so it also depends on the column
types pandas reads. A pandas release that parses a file differently would
change it. In that case compare the data before moving the pin.

## What this is not

It is not a data hub. Nothing is hosted, mirrored or re-licensed here. The
router saves you from remembering three loading conventions and gives each
frame a record of where it came from. For public statistics, use the
official FRED and World Bank servers and the readers in
[the data MCP guide](data_mcp_ingestion.md).
