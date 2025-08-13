import numpy as np

from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor
from sklearn.datasets import make_regression, make_classification

def test_regressors_fit():
    X, y = make_regression(n_samples=100, n_features=5, noise=0.1, random_state=0)
    for model in [
        DecisionTreeRegressor(),
        DecisionTreeRegressor(ccp_alpha=0.01),
        RandomForestRegressor(n_estimators=10, random_state=0)
    ]:
        model.fit(X, y)  # should not error
        preds = model.predict(X)
        assert preds.shape == y.shape

def test_classifiers_fit():
    X, y = make_classification(n_samples=100, n_features=5, n_classes=3, random_state=0)
    for model in [
        DecisionTreeClassifier(),
        DecisionTreeClassifier(ccp_alpha=0.01)
    ]:
        model.fit(X, y)
        preds = model.predict(X)
        assert preds.shape == y.shape
