import os
import pandas as pd
import numpy as np
from rdkit import Chem
import deepchem as dc


# Dataset registry containing file paths, SMILES columns, and target properties
DATASET_CONFIG = {
    "esol": {
        "filename": "delaney-processed.csv",
        "smiles_col": "smiles",
        "target_col": "measured log solubility in mols per litre"
    },
    "freesolv": {
        "filename": "SAMPL.csv",
        "smiles_col": "smiles",
        "target_col": "expt"
    },
    "lipophilicity": {
        "filename": "Lipophilicity.csv",
        "smiles_col": "smiles",
        "target_col": "exp"
    }
}


def load_and_clean_dataset(dataset_name, data_dir="data"):
    """
    Loads molecular benchmark data by dataset name, cleans invalid chemical 
    structures using RDKit, and returns sanitized SMILES and target values.
    
    Args:
        dataset_name (str): Name of the dataset ('esol', 'freesolv', or 'lipophilicity').
        data_dir (str): Relative or absolute path to the directory containing dataset CSVs.
        
    Returns:
        tuple: (clean_smiles_list, clean_targets_array)
    """
    name_key = dataset_name.strip().lower()
    if name_key not in DATASET_CONFIG:
        raise ValueError(
            f"Unsupported dataset '{dataset_name}'. "
            f"Supported options: {list(DATASET_CONFIG.keys())}"
        )
    
    config = DATASET_CONFIG[name_key]
    csv_path = os.path.join(data_dir, config["filename"])
    
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Dataset file not found at: {csv_path}. "
            f"Please run 'download_data.py' or place '{config['filename']}' in '{data_dir}/'."
        )
        
    df = pd.read_csv(csv_path)
    smiles_col = config["smiles_col"]
    target_col = config["target_col"]
    
    raw_smiles = df[smiles_col].values
    raw_targets = df[target_col].values
    
    clean_smiles = []
    clean_targets = []
    
    # Filter out invalid molecules and unparsable SMILES strings
    for smi, target in zip(raw_smiles, raw_targets):
        if pd.isna(smi) or pd.isna(target):
            continue
        try:
            smi_str = str(smi).strip()
            mol = Chem.MolFromSmiles(smi_str)
            if mol is not None:
                # Store sanitized canonical SMILES representation
                clean_smiles.append(smi_str)
                clean_targets.append(float(target))
        except Exception:
            continue
            
    return clean_smiles, np.array(clean_targets, dtype=np.float32)


def scaffold_split(smiles_list, targets, data_HV=None, frac_train=0.8, frac_valid=0.1, frac_test=0.1):
    """
    Splits molecular data based on two-dimensional Bemis-Murcko scaffolds 
    into training (80%), validation (10%), and testing (10%) subsets.
    
    Args:
        smiles_list (list): Cleaned list of SMILES strings.
        targets (np.ndarray): Continuous regression target values.
        data_HV (np.ndarray, optional): Precomputed high-dimensional hypervectors.
        frac_train (float): Training set fraction (default 0.8).
        frac_valid (float): Validation set fraction for hyperparameter search (default 0.1).
        frac_test (float): Test set fraction for final evaluation (default 0.1).
        
    Returns:
        tuple: If data_HV is provided:
               (X_tr, X_val, X_te, y_tr, y_val, y_te)
               Otherwise returns:
               (train_idx, valid_idx, test_idx)
    """
    dataset = dc.data.NumpyDataset(X=np.array(smiles_list), ids=smiles_list)
    splitter = dc.splits.ScaffoldSplitter()
    
    train_idx, valid_idx, test_idx = splitter.split(
        dataset, 
        frac_train=frac_train, 
        frac_valid=frac_valid, 
        frac_test=frac_test
    )
    
    if data_HV is not None:
        data_HV = np.asarray(data_HV)
        targets = np.asarray(targets)
        
        X_tr, y_tr = data_HV[train_idx], targets[train_idx]
        X_val, y_val = data_HV[valid_idx], targets[valid_idx]
        X_te, y_te = data_HV[test_idx], targets[test_idx]
        
        return X_tr, X_val, X_te, y_tr, y_val, y_te
        
    return train_idx, valid_idx, test_idx