"""
Unified data preprocessing and splitting utilities.
"""

import numpy as np
from sklearn.preprocessing import StandardScaler, normalize


def _resolve_scaffold_split():
    """Lazily resolve scaffold_split after project import paths are configured."""
    try:
        from src.utils.dataset import scaffold_split
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Unable to import src.utils.dataset.scaffold_split. "
            "Call ensure_project_imports() before using prepare_and_split_data()."
        ) from exc
    return scaffold_split


def prepare_and_split_data(smiles_list, targets, data_HV, seed=42, apply_l2_norm=True):
    """
    Unified data preparation pipeline: split, target-standardize, and feature-normalize.
    
    This function encapsulates the standard 80/10/10 scaffold split followed by
    target standardization and optional feature L2 normalization that is repeated
    across all experiments.
    
    Args:
        smiles_list (list): List of SMILES strings
        targets (np.ndarray or list): Target property values
        data_HV (np.ndarray): Pre-computed hypervector features (shape: [n_samples, dim])
        seed (int): Random seed for reproducibility. Default: 42
        apply_l2_norm (bool): Apply L2 normalization to features. Default: True
    
    Returns:
        dict: Dictionary containing:
            - 'X_tr_scaled': Normalized training features
            - 'X_val_scaled': Normalized validation features
            - 'X_te_scaled': Normalized test features
            - 'y_tr_scaled': Standardized training targets
            - 'y_val_scaled': Standardized validation targets
            - 'y_te_scaled': Standardized test targets (original scale reference)
            - 'y_scaler': Fitted StandardScaler for targets (for inverse transform)
            - 'x_scaler': None (kept for backward compatibility)
            - 'y_te_original': Test targets in original scale
    """
    np.random.seed(seed)
    
    scaffold_split = _resolve_scaffold_split()

    # 1. Scaffold Split: 80% Train / 10% Valid / 10% Test
    X_tr, X_val, X_te, y_tr, y_val, y_te = scaffold_split(
        smiles_list, targets, data_HV=data_HV,
        frac_train=0.8, frac_valid=0.1, frac_test=0.1,
        random_state=seed
    )
    
    # 2. Target Standardization
    y_tr_arr = np.asarray(y_tr, dtype=np.float64).flatten()
    y_val_arr = np.asarray(y_val, dtype=np.float64).flatten()
    y_te_arr = np.asarray(y_te, dtype=np.float64).flatten()
    
    y_scaler = StandardScaler()
    y_tr_scaled = y_scaler.fit_transform(y_tr_arr.reshape(-1, 1)).flatten()
    y_val_scaled = y_scaler.transform(y_val_arr.reshape(-1, 1)).flatten()
    y_te_scaled = y_scaler.transform(y_te_arr.reshape(-1, 1)).flatten()
    
    # 3. Feature handling: no StandardScaler, keep raw HVs.
    X_tr_scaled = np.asarray(X_tr, dtype=np.float64)
    X_val_scaled = np.asarray(X_val, dtype=np.float64)
    X_te_scaled = np.asarray(X_te, dtype=np.float64)
    
    # 4. Optional L2 Normalization
    if apply_l2_norm:
        X_tr_scaled = normalize(X_tr_scaled, norm='l2', axis=1)
        X_val_scaled = normalize(X_val_scaled, norm='l2', axis=1)
        X_te_scaled = normalize(X_te_scaled, norm='l2', axis=1)
    
    return {
        'X_tr_scaled': X_tr_scaled,
        'X_val_scaled': X_val_scaled,
        'X_te_scaled': X_te_scaled,
        'y_tr_scaled': y_tr_scaled,
        'y_val_scaled': y_val_scaled,
        'y_te_scaled': y_te_scaled,
        'y_tr_original': y_tr_arr,
        'y_val_original': y_val_arr,
        'y_scaler': y_scaler,
        'x_scaler': None,
        'y_te_original': y_te_arr
    }


def get_train_val_test_splits(smiles_list, targets, data_HV, seed=42):
    """
    Get 80/10/10 scaffold splits without standardization/normalization.
    Useful when you need raw splits for custom processing.
    
    Returns:
        tuple: (X_tr, X_val, X_te, y_tr, y_val, y_te)
    """
    scaffold_split = _resolve_scaffold_split()
    return scaffold_split(
        smiles_list, targets, data_HV=data_HV,
        frac_train=0.8, frac_valid=0.1, frac_test=0.1,
        random_state=seed
    )
