# polars, Arrow and other DataFrame libraries

Every `sp.*` function takes a polars `DataFrame` or `LazyFrame` wherever it
takes a pandas DataFrame, and so does any argument that holds data
(`data=`, `newdata=`, a positional frame). The same goes for a pyarrow
`Table` or `RecordBatch`, for any object that speaks the Arrow PyCapsule
stream protocol (`__arrow_c_stream__`), and for any object that speaks
the DataFrame interchange protocol (`__dataframe__`).

```python
import polars as pl
import statspai as sp

df = pl.read_parquet("panel.parquet")
fit = sp.regress("y ~ x + C(region)", data=df, vce="cluster firm")
cs = sp.callaway_santanna(df.lazy(), y="y", g="first_treat", t="year", i="firm")
```

## What happens

The frame is converted to pandas when the function is called; a
`LazyFrame` is collected first. Results are the usual StatsPAI objects,
and tables inside them are pandas unless you ask for polars (next
section). Functions that hand the data itself back with columns added or
changed, such as `sp.winsor`, return the type they were given.

The `predict` methods of result objects take the same frames, so a polars
workflow can fit and predict with one frame type. `fit.predict(new)`
returns what `fit.predict(new.to_pandas())` returns, in the row order of
`new`.

The numbers are the pandas numbers: a test fits the same models on the
same data as pandas, polars, a polars `LazyFrame` and an Arrow table and
requires identical coefficients and standard errors
(`tests/test_frame_input.py`).

polars needs pyarrow to hand a frame to pandas, so install both:
`pip install "statspai[polars]"`. Neither is imported unless such an
object is passed.

## Getting polars back

`sp.set_frame_output("polars")` makes the tables your code receives polars
DataFrames. It covers three kinds of table.

- Tables returned by `sp.*` functions, also as a value of a returned
  `dict` or an item of a returned `list` or `tuple`
  (`sp.itcv(fit, "x")["impacts"]`).
- The `tidy()` and `glance()` tables of every result.
- `result.matched_data` after matching.

```python
sp.set_frame_output("polars")

m = sp.match(df, y="y", treat="treat", covariates=["x"], pscore="ps",
             replace=False)
m.matched_data.filter(pl.col("_weight") > 0)

fit = sp.regress("y ~ treat + x", data=df)
fit.tidy()
```

polars has no index. An index that carries information becomes a column:
a named index keeps its name (`control` in `sp.itcv(...)["impacts"]`) and
an unnamed index of labels is called `index`. An unnamed integer index is
the row number and is dropped.

The setting lasts for the session. In a `with` block it applies to that
block only, and to its own thread or task:

```python
with sp.set_frame_output("polars"):
    table = fit.tidy()
```

`sp.get_frame_output()` says which type is in force. The default is
`"pandas"`, as in earlier releases, so existing code that calls
`pl.from_pandas(m.matched_data)` keeps working until you opt in.

Other attributes of a result (`params`, `vcov()`, `model_info`) stay
pandas. So does everything StatsPAI passes to itself: `sp.regtable`,
`to_latex()` and the matching diagnostics read the pandas tables whatever
the setting. A table polars cannot hold, such as a column of mixed Python
objects, raises an error that names the call.

## What it does not do

The conversion copies the data once, so a frame that only fits in memory
as Arrow will not fit as pandas. For very large HDFE problems,
`sp.fast.demean_polars` and `sp.fast.fepois_polars` extract only the
columns they need.

Because a converted frame exists only during the call, `sp.vcov(result,
vce=...)` cannot refit from it afterwards; pass the data again with
`data=`.
