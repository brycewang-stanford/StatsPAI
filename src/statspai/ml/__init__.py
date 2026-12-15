"""Prediction models with one interface: trees, random forests, boosting,
support vector machines, nearest neighbours and feed-forward networks.

Every function takes ``(data, y, x)`` or a ``formula=``, keeps the names and
levels of the columns, reports variable importance by variable (not by
dummy), cross-validates on folds the caller can supply, and predicts on a
DataFrame. The functions are reached as ``sp.tree``, ``sp.random_forest``,
``sp.boosting``, ``sp.svm``, ``sp.knn`` and ``sp.neural_net``.
"""
