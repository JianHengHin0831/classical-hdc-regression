import numpy as np
from scipy.special import softmax


class IterativeFeedbackHDRegressor:
    """
    Multi-Cluster Iterative Feedback HDC Regressor.
    
    Mitigates the 'Isotropy Trap' using K-cluster hypervector models 
    weighted by cosine similarity Softmax confidence, updated iteratively 
    via the Delta rule.
    """
    
    def __init__(self, num_models=4, learning_rate=0.005, cluster_lr=0.05, epochs=100):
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
        self.models = None
        self.clusters = None
        
    def fit(self, X, y):
        """
        Fits the multi-cluster models using iterative error feedback.
        
        Args:
            X (np.ndarray): L2-normalized feature matrix of shape (N, D).
            y (np.ndarray): Standardized continuous targets vector of shape (N,).
            
        Returns:
            self: Fitted estimator instance.
        """
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).flatten()
        
        num_samples, dim = X.shape
        self.models = np.zeros((self.num_models, dim), dtype=np.float64)
        
        # Initialize cluster anchors from random heterogeneous training samples
        if self.num_models > 1:
            self.clusters = np.random.choice([-1.0, 1.0], size=(self.num_models, dim))
        else:
            self.clusters = np.zeros((1, dim), dtype=np.float64)
            
        for epoch in range(self.epochs):
            # Shuffle each epoch to eliminate order bias
            perm = np.random.permutation(num_samples)
            X_shuffled = X[perm]
            y_shuffled = y[perm]
            
            for i in range(num_samples):
                sample = X_shuffled[i]
                target = y_shuffled[i]
                
                if self.num_models > 1:
                    # 1. Cosine similarity converted to confidence weights via Softmax
                    cluster_norms = np.linalg.norm(self.clusters, axis=1) * np.linalg.norm(sample) + 1e-8
                    sims = np.dot(self.clusters, sample) / cluster_norms
                    sims_norm = (sims + 1.0) / 2.0
                    weights = sims_norm / (np.sum(sims_norm) + 1e-8)
                    
                    # 2. Weighted ensemble prediction
                    preds = np.dot(self.models, sample)
                    y_pred = np.sum(weights * preds)
                    
                    # 3. Delta rule error feedback update
                    error = target - y_pred
                    for k in range(self.num_models):
                        self.models[k] += self.learning_rate * error * weights[k] * sample
                        
                    # 4. Update closest cluster anchor
                    best_k = np.argmax(sims)
                    self.clusters[best_k] += self.cluster_lr * (1.0 - weights[best_k]) * sample
                else:
                    y_pred = np.dot(self.models[0], sample)
                    error = target - y_pred
                    self.models[0] += self.learning_rate * error * sample
                    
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
        num_queries = X.shape[0]
        preds_out = np.zeros(num_queries, dtype=np.float64)
        
        for i in range(num_queries):
            sample = X[i]
            if self.num_models > 1:
                cluster_norms = np.linalg.norm(self.clusters, axis=1) * np.linalg.norm(sample) + 1e-8
                sims = np.dot(self.clusters, sample) / cluster_norms
                sims_norm = (sims + 1.0) / 2.0
                weights = sims_norm / (np.sum(sims_norm) + 1e-8)
                preds = np.dot(self.models, sample)
                preds_out[i] = np.sum(weights * preds)
            else:
                preds_out[i] = np.dot(self.models[0], sample)
                
        return preds_out