"""estimators.py : estimateur personnalisé partagé par train.py, predict.py et app.py."""
from sklearn.base import BaseEstimator, RegressorMixin, clone


class DeltaRegressor(BaseEstimator, RegressorMixin):
    """Apprend la CORRECTION à la persistance (y - pm2_5 actuelle), puis la rajoute."""

    def __init__(self, model):
        self.model = model

    def fit(self, X, y):
        self.model_ = clone(self.model).fit(X, y - X["pm2_5"])
        return self

    def predict(self, X):
        return self.model_.predict(X) + X["pm2_5"].to_numpy()

    @property
    def feature_importances_(self):
        return self.model_.feature_importances_