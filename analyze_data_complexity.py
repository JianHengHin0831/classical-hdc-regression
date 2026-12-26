import os
import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors, GraphDescriptors

# Dataset paths and corresponding SMILES column names
DATASETS = {
    "ESOL (delaney)": {
        "path": "data/delaney-processed.csv",
        "smiles_col": "smiles"  # Fallback detection will handle variants such as 'SMILES'
    },
    "FreeSolv (SAMPL)": {
        "path": "data/SAMPL.csv",
        "smiles_col": "smiles"
    },
    "Lipophilicity": {
        "path": "data/Lipophilicity.csv",
        "smiles_col": "smiles"
    }
}

def analyze_molecule_complexity(smiles_series):
    """
     Compute core cheminformatics complexity descriptors:
     1. Heavy Atom Count: molecular physical size
     2. Molecular Weight (MW)
     3. Bertz Complexity (BertzCT): topological complexity
         (branching, ring systems, heteroatoms, and symmetry)
     4. Num Rings: total ring count
     5. Num Aromatic Rings: aromatic ring count
     6. Rotatable Bonds: proxy for 3D flexibility
     7. Fraction CSP3: ratio of sp3-hybridized carbons
         (degree of 3D character vs planar structure)
    """
    metrics = {
        "Heavy_Atoms": [],
        "Mol_Weight": [],
        "Bertz_Complexity": [],
        "Num_Rings": [],
        "Aromatic_Rings": [],
        "Rotatable_Bonds": [],
        "Fraction_CSP3": []
    }
    
    valid_count = 0
    for smi in smiles_series:
        if not isinstance(smi, str):
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
            
        valid_count += 1
        metrics["Heavy_Atoms"].append(mol.GetNumHeavyAtoms())
        metrics["Mol_Weight"].append(Descriptors.MolWt(mol))
        metrics["Bertz_Complexity"].append(GraphDescriptors.BertzCT(mol))
        metrics["Num_Rings"].append(rdMolDescriptors.CalcNumRings(mol))
        metrics["Aromatic_Rings"].append(rdMolDescriptors.CalcNumAromaticRings(mol))
        metrics["Rotatable_Bonds"].append(rdMolDescriptors.CalcNumRotatableBonds(mol))
        metrics["Fraction_CSP3"].append(rdMolDescriptors.CalcFractionCSP3(mol))
        
    summary = {}
    for k, v in metrics.items():
        summary[f"{k}_Mean"] = np.mean(v)
        summary[f"{k}_Std"] = np.std(v)
        summary[f"{k}_Median"] = np.median(v)
        summary[f"{k}_Max"] = np.max(v)
        
    summary["Valid_Molecules"] = valid_count
    return summary

def main():
    print("=" * 80)
    print("      MoleculeNet Physicochemical Dataset Structural/Topological Complexity Analysis")
    print("=" * 80)
    
    all_summaries = {}
    
    for name, config in DATASETS.items():
        path = config["path"]
        if not os.path.exists(path):
            print(f"[-] File not found: {path}. Please check the path.")
            continue
            
        df = pd.read_csv(path)
        # Auto-detect SMILES column name with case-insensitive fallback
        col = config["smiles_col"]
        if col not in df.columns:
            possible_cols = [c for c in df.columns if "smiles" in c.lower()]
            if possible_cols:
                col = possible_cols[0]
            else:
                print(f"[-] SMILES column not found in {name}. Available columns: {df.columns.tolist()}")
                continue
                
        print(f"[+] Analyzing {name} ({len(df)} rows)...")
        summary = analyze_molecule_complexity(df[col])
        all_summaries[name] = summary

    # Assemble a side-by-side comparison table
    df_res = pd.DataFrame(all_summaries).T
    
    # Select key mean metrics for concise comparison
    mean_cols = [
        "Valid_Molecules", 
        "Heavy_Atoms_Mean", 
        "Mol_Weight_Mean", 
        "Num_Rings_Mean", 
        "Aromatic_Rings_Mean", 
        "Bertz_Complexity_Mean", 
        "Rotatable_Bonds_Mean",
        "Fraction_CSP3_Mean"
    ]
    
    display_df = df_res[mean_cols].copy()
    display_df.columns = [
        "Valid Molecules", 
        "Mean Heavy Atom Count", 
        "Mean Molecular Weight (MW)", 
        "Mean Total Ring Count", 
        "Mean Aromatic Ring Count", 
        "Mean Bertz Topological Complexity", 
        "Mean Rotatable Bond Count", 
        "Mean Fraction CSP3"
    ]
    
    print("\n" + "=" * 80)
    print("                        Core Complexity Metrics (Mean) Comparison")
    print("=" * 80)
    print(display_df.round(2).to_markdown())
    print("=" * 80)
    
    # Save the full statistics table for reporting
    df_res.to_csv("dataset_complexity_metrics.csv")
    print("[✓] Detailed statistics exported to: dataset_complexity_metrics.csv")

if __name__ == "__main__":
    main()