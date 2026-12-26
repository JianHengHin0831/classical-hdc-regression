import numpy as np
from scipy.special import softmax


class IterativeFeedbackHDRegressor:
    """
    Multi-Cluster Iterative Feedback HDC Regressor.
    
    Mitigates the 'Isotropy Trap' using K-cluster hypervector models 
    weighted by cosine similarity Softmax confidence, updated iteratively 
    via the Delta rule.
    """
    
    def __init__(self, num_models=4, learning_rate=0.01, cluster_lr=0.05, epochs=100, temperature=0.05, batch_size=32):
        """
        Initializes the multi-cluster iterative HDC regressor.
        
        Args:
            num_models (int): Number of sub-model clusters (K) to partition hyperspace.
            learning_rate (float): Step size for Delta rule weight updates.
            cluster_lr (float): Step size for pulling cluster anchors toward samples.
            epochs (int): Number of retraining epochs over the training dataset.
        """
        self.num_models = int(num_models)
        self.learning_rate = float(learning_rate)
        self.cluster_lr = float(cluster_lr)
        self.epochs = int(epochs)
        self.temperature = float(temperature)
        self.batch_size = int(batch_size)
        self.models = None
        self.biases = None
        self.clusters = None

    def _validate_hyperparams(self):
        if self.num_models < 1:
            raise ValueError("num_models must be >= 1.")
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be > 0.")
        if self.cluster_lr < 0.0:
            raise ValueError("cluster_lr must be >= 0.")
        if self.epochs < 1:
            raise ValueError("epochs must be >= 1.")
        if self.temperature <= 0.0:
            raise ValueError("temperature must be > 0.")
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1.")
        
    def fit(self, X, y):
        """
        Fits the multi-cluster models using iterative error feedback.
        
        Args:
            X (np.ndarray): L2-normalized feature matrix of shape (N, D).
            y (np.ndarray): Standardized continuous targets vector of shape (N,).
            
        Returns:
            self: Fitted estimator instance.
        """
        self._validate_hyperparams()

        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).flatten()

        if X.ndim != 2:
            raise ValueError("X must be a 2D array of shape (N, D).")
        if y.ndim != 1:
            raise ValueError("y must be a 1D array of shape (N,).")
        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y must contain the same number of samples.")
        if X.shape[0] == 0:
            raise ValueError("X and y must be non-empty.")
        
        num_samples, dim = X.shape

        if self.num_models > 1 and self.num_models > num_samples:
            raise ValueError(
                "num_models cannot exceed the number of training samples when using multi-model mode."
            )

        self.models = np.zeros((self.num_models, dim), dtype=np.float64)
        self.biases = np.zeros(self.num_models, dtype=np.float64)
        
        # Initialize cluster anchors from random heterogeneous training samples
        if self.num_models > 1:
            init_idx = np.random.choice(num_samples, size=self.num_models, replace=False)
            self.clusters = X[init_idx].copy()
            self.clusters /= np.linalg.norm(self.clusters, axis=1, keepdims=True) + 1e-8
        else:
            self.clusters = np.zeros((1, dim), dtype=np.float64)
            
        for epoch in range(self.epochs):
            # Shuffle each epoch to eliminate order bias
            perm = np.random.permutation(num_samples)
            X_shuffled = X[perm]
            y_shuffled = y[perm]
            
            for i in range(0, num_samples, self.batch_size):
                batch_X = X_shuffled[i:i + self.batch_size]
                batch_y = y_shuffled[i:i + self.batch_size]
                curr_batch_size = batch_X.shape[0]
                
                if self.num_models > 1:
                    # 1. Cosine similarity converted to confidence weights via Softmax
                    sims = np.dot(batch_X, self.clusters.T)
                    weights = softmax(sims / self.temperature, axis=1)
                    
                    # 2. Weighted ensemble prediction
                    preds = np.dot(batch_X, self.models.T) + self.biases
                    y_pred = np.sum(weights * preds, axis=1)
                    
                    # 3. Delta rule error feedback update
                    error = batch_y - y_pred
                    grad = (weights * error[:, None])
                    self.models += self.learning_rate * np.dot(grad.T, batch_X)
                    self.biases += self.learning_rate * np.sum(grad, axis=0)
                        
                    # 4. Update closest cluster anchor (RegHD: C_l = C_l + (1 - S_l) * S)
                    best_k = np.argmax(sims, axis=1)
                    sim_val = np.clip(np.max(sims, axis=1), 0.0, 1.0)
                    for k in range(self.num_models):
                        mask = (best_k == k)
                        if np.any(mask):
                            pull = np.dot(1.0 - sim_val[mask], batch_X[mask]) / np.sum(mask)
                            self.clusters[k] += self.cluster_lr * pull
                            self.clusters[k] /= np.linalg.norm(self.clusters[k]) + 1e-8
                else:
                    y_pred = np.dot(batch_X, self.models[0]) + self.biases[0]
                    error = batch_y - y_pred
                    self.models[0] += self.learning_rate * np.dot(error, batch_X)
                    self.biases[0] += self.learning_rate * np.sum(error)
                    
        return self
        
    def predict(self, X):
        """
        Predicts continuous values for query hypervectors.
        
        Args:
            X (np.ndarray): Query hyperdimensional matrix of shape (M, D).
            
        Returns:
            np.ndarray: Predicted continuous values of shape (M,).
        """
        X = np.asarray(X, dtype=np.float64)
        X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
        if self.num_models > 1:
            sims = np.dot(X, self.clusters.T)
            weights = softmax(sims / self.temperature, axis=1)
            preds = np.dot(X, self.models.T) + self.biases
            return np.sum(weights * preds, axis=1)
        else:
            return np.dot(X, self.models[0]) + self.biases[0]