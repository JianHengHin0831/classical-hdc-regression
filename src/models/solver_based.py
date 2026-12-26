import numpy as np
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.metrics import mean_squared_error


class ClosedFormSolverHDRegressor:
  """Closed-Form Solver-based HDC Regressor (Ridge Regression in Hypervector Space).

  Paper References:
      - Section I & Eq. (1)-(2): y_hat = w^T phi(x), w* = argmin ||y - Zw||_2^2
      + lambda ||w||_2^2
      - Section IV-A5 & Eq. (24)-(27): FLASH closed-form ridge estimator:
        w* = (Z^T Z + lambda * I)^(-1) Z^T y
  """

  def __init__(self, l2_reg=1.0, fit_intercept=True):
    """Args:

        l2_reg (float): Regularization parameter lambda (default: 1.0).
        fit_intercept (bool): Whether to calculate intercept for this model.
    """
    self.l2_reg = float(l2_reg)
    self.fit_intercept = fit_intercept
    self.model = Ridge(
        alpha=self.l2_reg, fit_intercept=self.fit_intercept, solver="auto"
    )
    self.w = None  # Regression Hypervector (in R^D)
    self.intercept = None

  def fit(self, Z, y):
    """Fits the regression hypervector w* via closed-form ridge regression (Eq.

    27).

    Args:
        Z (np.ndarray): High-dimensional encoded feature matrix of shape (N, D).
        y (np.ndarray): Continuous targets vector of shape (N,).
    """
    Z = np.asarray(Z, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).flatten()

    self.model.fit(Z, y)
    self.w = self.model.coef_  # Extracted Regression Hypervector w*
    self.intercept = self.model.intercept_
    return self

  def predict(self, Z):
    """Predicts continuous values: y_hat = Z @ w + intercept (Eq. 24).

    Args:
        Z (np.ndarray): Query high-dimensional matrix of shape (M, D).

    Returns:
        np.ndarray: Predicted scalar values of shape (M,).
    """
    Z = np.asarray(Z, dtype=np.float64)
    return self.model.predict(Z)

  def tune_lambda(
      self,
      Z_train,
      y_train,
      Z_val=None,
      y_val=None,
      lambda_candidates=None,
      cv=5,
  ):
    """Tunes regularization parameter lambda (alpha) using validation set or K-fold CV.

    Matches the tuning grid specified in Table 7 of the paper
    """
    if lambda_candidates is None:
      lambda_candidates = np.logspace(-4, 2, 50)

    if Z_val is not None and y_val is not None:
      # Option A: Tuning on an explicit validation hold-out set
      best_mse = float("inf")
      best_alpha = lambda_candidates[0]

      for alpha in lambda_candidates:
        temp_model = Ridge(
            alpha=alpha, fit_intercept=self.fit_intercept, solver="auto"
        )
        temp_model.fit(Z_train, y_train)
        val_preds = temp_model.predict(Z_val)
        val_mse = mean_squared_error(y_val, val_preds)

        if val_mse < best_mse:
          best_mse = val_mse
          best_alpha = alpha

      self.l2_reg = float(best_alpha)
      self.model = Ridge(
          alpha=self.l2_reg, fit_intercept=self.fit_intercept, solver="auto"
      )
      self.fit(Z_train, y_train)
    else:
      # Option B: Cross-Validation over training set (Paper protocol Section VI-A5)
      ridge_cv = RidgeCV(
          alphas=lambda_candidates, cv=cv, fit_intercept=self.fit_intercept
      )
      ridge_cv.fit(Z_train, y_train)
      self.l2_reg = float(ridge_cv.alpha_)
      self.model = Ridge(alpha=self.l2_reg, fit_intercept=self.fit_intercept, solver="auto")
      self.model.fit(Z_train, y_train)
      self.w = self.model.coef_
      self.intercept = self.model.intercept_

    return self.l2_reg