import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "common.py")).read())
# Scope note, not a like-for-like row: cross-fitted partially linear IV with linear nuisances.
# With OLS learners the target is the same linear IV coefficient, so it should land near 2SLS.
from sklearn.linear_model import LinearRegression
import doubleml as dml
from econml.iv.dml import OrthoIV
version("doubleml", "econml", "scikit-learn")
np.random.seed(1)
d = dml.DoubleMLData(CARD, y_col="lwage", d_cols="educ", z_cols="nearc4", x_cols=XS)
m = dml.DoubleMLPLIV(d, LinearRegression(), LinearRegression(), LinearRegression(), n_folds=5, n_rep=20).fit()
out("just", "doubleml_pliv_b", m.coef[0]); out("just", "doubleml_pliv_se", m.se[0])
e = OrthoIV(model_y_xw=LinearRegression(), model_t_xw=LinearRegression(), model_z_xw=LinearRegression(), cv=5, mc_iters=20, random_state=1)
e.fit(CARD["lwage"].to_numpy(), CARD["educ"].to_numpy(), Z=CARD["nearc4"].to_numpy(), W=CARD[XS].to_numpy(float))
out("just", "econml_orthoiv_b", e.intercept_); out("just", "econml_orthoiv_se", e.intercept__inference().stderr)
