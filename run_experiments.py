
import os
import time
import json
import argparse
import numpy as np
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.model_selection import train_test_split

# Import custom utilities, encoders, and models
from src.utils.dataset import load_and_clean_dataset, scaffold_split
from src.utils.metrics import (
    calculate_regression_metrics,
    aggregate_seeded_runs,
    compute_wilcoxon_signed_rank,
    format_metrics_summary
)
from src.encoders.smiles_encoder import MoleHDSMILESEncoder
from src.encoders.hdf_encoder import HDFEncoder
from src.encoders.advanced_encoder import AdvancedGraphEncoder
from src.models.core_algebraic import CoreAlgebraicHDRegressor
from src.models.iterative_based import IterativeFeedbackHDRegressor
from src.models.solver_based import ClosedFormSolverHDRegressor


class NpEncoder(json.JSONEncoder):
    """Custom JSON encoder to prevent NumPy serialization errors."""
    def default(self, obj):
        if isinstance(obj, (np.integer, np.floating)):
            return obj.item()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.bool_, bool)):
            return bool(obj)
        return super().default(obj)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Unified Benchmark Runner for Classical HDC Molecular Regression."
    )
    # Dataset arguments
    parser.add_argument("--dataset", type=str, default="esol", choices=["esol", "freesolv", "lipophilicity"])
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--split_type", type=str, default="scaffold", choices=["random", "scaffold"],
                        help="Data partitioning method: 'random' for standard split, 'scaffold' for OOD evaluation.")
    
    # Representation / Encoder arguments
    parser.add_argument(
        "--encoder", type=str, default="smiles", choices=["smiles", "hdf", "advanced"],
        help="Molecular representation encoder: 'smiles' for Phase 1 baseline, 'hdf' for package wrapper, 'advanced' for scratch HDF encoder."
    )
    parser.add_argument("--dim", type=int, default=512, help="Hypervector dimensionality (D).")
    parser.add_argument("--gramsize", type=int, default=3, help="N-gram window size for 1D SMILES encoder.")
    parser.add_argument("--depth", type=int, default=3, help="Message passing depth (L hops) for graph encoders.")
    parser.add_argument("--sigma", type=float, default=1.0, help="Continuous attribute step scale / bandwidth (sigma) for FPE.")
    
    # Evaluation arguments
    parser.add_argument("--iterations", type=int, default=5, help="Number of seeded cross-validation runs.")
    parser.add_argument(
        "--model", type=str, default="all", choices=["all", "core_algebraic", "iterative", "solver"],
        help="Regression model paradigm to evaluate."
    )
    parser.add_argument("--output_dir", type=str, default="outputs/experiments")
    return parser.parse_args()


def run_benchmark_for_model(model_key, X_smiles, targets, data_HV, iterations, split_type, encoder_type):
    metrics_history = []
    test_errors_list = []
    
    print(f"--- Running Paradigm: {model_key.upper()} (Runs: {iterations}) ---")
    
    for run_idx in range(iterations):
        seed = 42 + run_idx * 100
        np.random.seed(seed)
        
        # 1. Dataset Partitioning (Scaffold vs Random)
        if split_type == "scaffold":
            X_tr, X_val, X_te, y_tr, y_val, y_te = scaffold_split(
                X_smiles, targets, data_HV=data_HV, 
                frac_train=0.8, frac_valid=0.1, frac_test=0.1,
                random_state=seed
            )
        else:
            # Standard 80/10/10 random split
            X_temp, X_te, y_temp, y_te = train_test_split(data_HV, targets, test_size=0.10, random_state=seed)
            X_tr, X_val, y_tr, y_val = train_test_split(X_temp, y_temp, test_size=0.1111, random_state=seed)
        
        # 2. Target Standardization (Z-score scaling)
        y_scaler = StandardScaler()
        y_tr_scaled = y_scaler.fit_transform(y_tr.reshape(-1, 1)).flatten()
        y_val_scaled = y_scaler.transform(y_val.reshape(-1, 1)).flatten()
        
        # 3. Feature Normalization (StandardScaler + L2 Normalization)
        x_scaler = StandardScaler()
        X_tr_scaled = x_scaler.fit_transform(X_tr)
        X_val_scaled = x_scaler.transform(X_val)
        X_te_scaled = x_scaler.transform(X_te)
        
        X_tr_scaled = normalize(X_tr_scaled, norm='l2')
        X_val_scaled = normalize(X_val_scaled, norm='l2')
        X_te_scaled = normalize(X_te_scaled, norm='l2')
        
        # 4. Model Training
        start_time = time.time()
        
        if model_key == "core_algebraic":
            model = CoreAlgebraicHDRegressor(num_levels=100, seed=seed)
            model.fit(X_tr_scaled, y_tr_scaled)
            
        elif model_key == "iterative":
            model = IterativeFeedbackHDRegressor(
                num_models=4, learning_rate=0.005, cluster_lr=0.05, epochs=100
            )
            model.fit(X_tr_scaled, y_tr_scaled)
            
        elif model_key == "solver":
            model = ClosedFormSolverHDRegressor(l2_reg=1.0)
            model.tune_lambda(X_tr_scaled, y_tr_scaled, X_val_scaled, y_val_scaled)
            
        train_time = time.time() - start_time
        
        # 5. Prediction and Inverse Scaling
        y_pred_scaled = model.predict(X_te_scaled)
        y_pred = y_scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
        
        # 6. Metrics Recording
        run_metrics = calculate_regression_metrics(y_te, y_pred)
        run_metrics["runtime_sec"] = float(train_time)
        metrics_history.append(run_metrics)
        
        test_errors = np.abs(y_te - y_pred)
        test_errors_list.extend(test_errors)
        
        print(f"  [Run {run_idx+1:02d}] R2: {run_metrics['r2']:.4f} | "
              f"RMSE: {run_metrics['rmse']:.4f} | "
              f"MAE: {run_metrics['mae']:.4f} | "
              f"Time: {train_time:.2f}s")
              
    summary = aggregate_seeded_runs(metrics_history)
    return summary, np.array(test_errors_list)


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    
    print("===============================================================")
    print("STARTING HDC REGRESSION BENCHMARKING EXPERIMENT")
    print(f"Dataset      : {args.dataset.upper()}")
    print(f"Encoder      : {args.encoder.upper()}")
    print(f"Split Type   : {args.split_type.upper()}")
    print(f"Dimension (D): {args.dim}")
    print(f"Iterations   : {args.iterations}")
    print("===============================================================\n")
    
    smiles_list, targets = load_and_clean_dataset(args.dataset, data_dir=args.data_dir)
    print(f"Dataset successfully loaded. Total valid molecules: {len(smiles_list)}\n")
    
    print(f"Encoding molecules using {args.encoder.upper()} encoder...")
    if args.encoder == "smiles":
        encoder = MoleHDSMILESEncoder(dim=args.dim, gramsize=args.gramsize, random_state=42)
        data_HV = encoder.encode(smiles_list)
    elif args.encoder == "hdf":
        encoder = HDFEncoder(dim=args.dim, depth=args.depth, seed=42)
        data_HV = encoder.encode(smiles_list)
    elif args.encoder == "advanced":
        encoder = AdvancedGraphEncoder(
            dim=args.dim,
            depth=args.depth,
            sigma=args.sigma,
            seed=42,
            use_global_attributes=True
        )
        data_HV = encoder.encode(smiles_list)
        
    print(f"Encoding complete. Hypervector matrix shape: {data_HV.shape}\n")
    
    if args.model == "all":
        models_to_run = ["core_algebraic", "iterative", "solver"]
    else:
        models_to_run = [args.model]
        
    results_dict = {}
    errors_dict = {}
    
    for model_key in models_to_run:
        summary, all_errors = run_benchmark_for_model(
            model_key, smiles_list, targets, data_HV, args.iterations, args.split_type, args.encoder
        )
        results_dict[model_key] = summary
        errors_dict[model_key] = all_errors
        
        print("\n" + format_metrics_summary(summary, model_name=model_key.upper(), dataset_name=args.dataset.upper()) + "\n")
        
    if "solver" in errors_dict and "iterative" in errors_dict:
        print("===============================================================")
        print("STATISTICAL HYPOTHESIS TESTING (RO3: Wilcoxon Signed-Rank Test)")
        print("---------------------------------------------------------------")
        test_result = compute_wilcoxon_signed_rank(
            errors_dict["solver"], errors_dict["iterative"], alternative="two-sided"
        )
        print(f"Wilcoxon Statistic      : {test_result['statistic']:.4f}")
        print(f"Asymptotic p-value      : {test_result['p_value']:.4e}")
        print(
            f"Statistically Significant (p < 0.05): {test_result['significant_at_0_05']}"
        )
        results_dict["hypothesis_test_solver_vs_iterative"] = test_result
        print("===============================================================\n")

    output_filename = f"results_{args.dataset}_{args.encoder}_{args.split_type}_{args.dim}dim_{int(time.time())}.json"
    output_path = os.path.join(args.output_dir, output_filename)
    with open(output_path, "w") as f:
        json.dump(results_dict, f, indent=4, cls=NpEncoder)
    print(f"Results successfully saved to: {output_path}")


if __name__ == "__main__":
    main()
   