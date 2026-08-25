from rdkit import Chem
import deepchem as dc
import numpy as np

def load_and_clean_dataset(csv_path, smiles_col='smiles', target_col='measured log solubility in mols per litre'):
    import pandas as pd
    df = pd.read_csv(csv_path)
    X_raw = df[smiles_col].values
    Y_raw = df[target_col].values
    
    X_clean, Y_clean = [], []
    for x, y in zip(X_raw, Y_raw):
        mol = Chem.MolFromSmiles(str(x).strip())
        if mol is not None:
            X_clean.append(str(x).strip())
            Y_clean.append(float(y))
    return X_clean, np.array(Y_clean)

def scaffold_split(X, Y, data_HV, test_size=0.2, random_state=42):
    splitter = dc.splits.ScaffoldSplitter()
    dataset = dc.data.NumpyDataset(X=np.array(X), ids=X)
    frac_test = test_size / 2
    frac_train = 1.0 - test_size
    train_idx, valid_idx, test_idx = splitter.split(
        dataset, frac_train=frac_train, frac_valid=frac_test, frac_test=frac_test
    )
    return (data_HV[train_idx], data_HV[test_idx], Y[train_idx], Y[test_idx])