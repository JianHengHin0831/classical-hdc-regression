import numpy as np
from sklearn.linear_model import RidgeCV, Ridge

class ClosedFormSolverHDRegressor:
    """
    Closed-Form Solver-based HDC Regressor implemented via Ridge regression.
    Resolves w* = (Z^T Z + lambda * I)^(-1) Z^T y.
    """
    def __init__(self, l2_reg=1.0):
        self.l2_reg = l2_reg
        self.model = Ridge(alpha=l2_reg, fit_intercept=True)
        
    def fit(self, Z, y):
        self.model.fit(Z, y)
        return self
        
    def predict(self, Z):
        return self.model.predict(Z)
        
    def tune_lambda(self, Z_train, y_train, Z_val, y_val, lambda_candidates=None):
        if lambda_candidates is None:
            lambda_candidates = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]
        self.model = RidgeCV(alphas=lambda_candidates)
        self.model.fit(Z_train, y_train)
        self.l2_reg = float(self.model.alpha_)
        return self.l2_reg