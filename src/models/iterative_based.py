import numpy as np
from sklearn.linear_model import SGDRegressor


class IterativeFeedbackHDRegressor:
    """
    Iterative Feedback-Driven HDC Regression Paradigm.
    
    This architecture maintains a global real-valued weight hypervector (M) 
    and iteratively refines it across multiple retraining epochs using the 
    Delta rule heuristic:
        M <- M + alpha * (y - y_hat) * S
        
    Mathematical formulation:
        Inference: y_hat = M^T * S
        Loss: L(M) = 1/2 * (y - M^T * S)^2 + lambda * ||M||_2^2
    """
    
    def __init__(self, learning_rate=0.005, epochs=100, l2_reg=1.0, random_state=42):
        """
        Initializes the iterative feedback HDC regressor.
        
        Args:
            learning_rate (float): Step size (alpha) for the Delta rule weight updates.
            epochs (int): Number of multi-epoch retraining iterations to mitigate order bias.
            l2_reg (float): Regularization parameter (penalty coefficient) to prevent overfitting.
            random_state (int): Seed for shuffling reproducibility.
        """
        self.learning_rate = float(learning_rate)
        self.epochs = int(epochs)
        self.l2_reg = float(l2_reg)
        self.random_state = int(random_state)
        
        # SGDRegressor directly implements the Delta rule with stochastic updates
        self.model = SGDRegressor(
            loss='squared_error',
            penalty='l2',
            alpha=self.l2_reg,
            max_iter=self.epochs,
            tol=1e-4,
            learning_rate='adaptive',
            eta0=self.learning_rate,
            early_stopping=False,
            shuffle=True,
            random_state=self.random_state
        )
        
    def fit(self, Z, y):
        """
        Fits the weight hypervector using iterative error feedback.
        
        Args:
            Z (np.ndarray): High-dimensional encoded feature matrix of shape (N, D).
            y (np.ndarray): Continuous target values vector of shape (N,).
            
        Returns:
            self: Fitted estimator instance.
        """
        Z = np.asarray(Z, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).flatten()
        
        self.model.fit(Z, y)
        return self
        
    def predict(self, Z):
        """
        Predicts continuous values using inner product with the converged model hypervector.
        
        Args:
            Z (np.ndarray): Query high-dimensional encoded matrix of shape (M, D).
            
        Returns:
            np.ndarray: Continuous predictions vector of shape (M,).
        """
        Z = np.asarray(Z, dtype=np.float64)
        return self.model.predict(Z)
        
    def tune_learning_rate(self, Z_train, y_train, Z_val, y_val, lr_candidates=None):
        """
        Tunes the learning rate (alpha) on the validation subset.
        
        Args:
            Z_train (np.ndarray): Training hypervectors.
            y_train (np.ndarray): Training targets.
            Z_val (np.ndarray): Validation hypervectors.
            y_val (np.ndarray): Validation targets.
            lr_candidates (list, optional): Candidate learning rates to evaluate.
            
        Returns:
            float: Optimal learning rate producing minimum validation RMSE.
        """
        if lr_candidates is None:
            lr_candidates = [1e-4, 5e-4, 1e-3, 5e-3, 1e-2]
            
        best_lr = lr_candidates[0]
        min_val_rmse = float('inf')
        
        for lr in lr_candidates:
            regressor = IterativeFeedbackHDRegressor(
                learning_rate=lr,
                epochs=self.epochs,
                l2_reg=self.l2_reg,
                random_state=self.random_state
            )
            regressor.fit(Z_train, y_train)
            val_preds = regressor.predict(Z_val)
            val_rmse = np.sqrt(np.mean((y_val - val_preds) ** 2))
            
            if val_rmse < min_val_rmse:
                min_val_rmse = val_rmse
                best_lr = lr
                
        # Re-initialize and refit with the best learning rate
        self.learning_rate = best_lr
        self.model.set_params(eta0=best_lr)
        self.fit(Z_train, y_train)
        return best_lr