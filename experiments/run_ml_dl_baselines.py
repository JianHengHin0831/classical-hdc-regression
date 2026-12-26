import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys
import time
import json
import argparse
from datetime import datetime
from typing import Dict, Any, List, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs
try:
    from rdkit.Chem import rdFingerprintGenerator
except ImportError:
    rdFingerprintGenerator = None
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

from utils import (
    ensure_project_imports,
    setup_publication_style,
    NpEncoder,
    plot_dual_bar_comparison,
    plot_bar_comparison,
    plot_parity_panels,
)

# Ensure imports from the project root directory
ensure_project_imports()

from src.utils.dataset import load_and_clean_dataset, scaffold_split
from src.utils.metrics import (
    calculate_regression_metrics,
    aggregate_seeded_runs,
    format_metrics_summary
)


# =====================================================================
# 1. Global Plotting Style (IEEE / ACM Publication Ready)
# =====================================================================
setup_publication_style()


# =====================================================================
# 2. Argument Parser & Utilities
# =====================================================================
def parse_args():
    parser = argparse.ArgumentParser(
        description="Benchmark Classical ML (SVM) and DL (DNN) Baselines on Pure CPU."
    )
    parser.add_argument("--datasets", nargs="+", default=["esol", "freesolv", "lipophilicity"],
                        help="Benchmark datasets to evaluate.")
    parser.add_argument("--models", nargs="+", default=["svm", "dnn"],
                        choices=["svm", "dnn"],
                        help="Baselines to train and evaluate.")
    parser.add_argument("--data_dir", type=str, default="data",
                        help="Directory containing benchmark datasets.")
    parser.add_argument("--iterations", type=int, default=10,
                        help="Number of independent seeded runs (n >= 5).")
    parser.add_argument("--output_dir", type=str, default="outputs",
                        help="Root directory for saving outputs.")
    return parser.parse_args()


# =====================================================================
# 3. Feature Extraction Routine (2048-bit ECFP4)
# =====================================================================
def compute_ecfp4_fingerprints(smiles_list: List[str], n_bits: int = 2048) -> np.ndarray:
    """Compute 2048-bit Morgan Fingerprints (ECFP4) using modern MorganGenerator."""
    if rdFingerprintGenerator is not None:
        generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=n_bits)
    else:
        generator = None

    fps = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            arr = np.zeros(n_bits, dtype=np.float32)
        else:
            if generator is not None:
                # Direct C++ NumPy export, eliminates deprecation warnings and accelerates extraction
                arr = generator.GetFingerprintAsNumPy(mol).astype(np.float32)
            else:
                fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=n_bits)
                arr = np.zeros(n_bits, dtype=np.float32)
                DataStructs.ConvertToNumpyArray(fp, arr)
        fps.append(arr)
        
    return np.asarray(fps, dtype=np.float32)


# =====================================================================
# 4. Baseline Model Training and Evaluation Routines
# =====================================================================
def train_evaluate_svm(X_tr, y_tr, X_val, y_val, X_te, y_te, y_scaler) -> Tuple[Dict[str, float], np.ndarray, float, float]:
    """Tune hyperparameters on validation set, then measure pure single-model training and inference time."""
    c_candidates = [1.0, 10.0, 100.0]
    gamma_candidates = ['scale', 0.01, 0.1]
    
    best_val_mse = float('inf')
    best_c = 10.0
    best_gamma = 'scale'
    
    # 1. Parameter selection on validation set (un-timed offline tuning phase)
    for c in c_candidates:
        for gamma in gamma_candidates:
            model = SVR(kernel='rbf', C=c, gamma=gamma, epsilon=0.1)
            model.fit(X_tr, y_tr)
            val_preds = model.predict(X_val)
            val_mse = mean_squared_error(y_val, val_preds)
            if val_mse < best_val_mse:
                best_val_mse = val_mse
                best_c = c
                best_gamma = gamma
                
    # 2. Measure pure single-model training latency of the optimal configuration
    final_model = SVR(kernel='rbf', C=best_c, gamma=best_gamma, epsilon=0.1)
    start_train = time.time()
    final_model.fit(X_tr, y_tr)
    train_time = time.time() - start_train
    
    # 3. Measure pure inference latency on the test partition
    start_infer = time.time()
    y_pred_s = final_model.predict(X_te)
    infer_time = time.time() - start_infer
    
    y_pred = y_scaler.inverse_transform(y_pred_s.reshape(-1, 1)).flatten()
    metrics = calculate_regression_metrics(y_te, y_pred)
    metrics["runtime_sec"] = float(train_time)
    metrics["infer_time_ms"] = float(infer_time * 1000.0)
    metrics["infer_per_mol_ms"] = float((infer_time * 1000.0) / len(X_te))
    return metrics, y_pred, train_time, infer_time


def train_evaluate_dnn(X_tr, y_tr, X_val, y_val, X_te, y_te, y_scaler, seed: int) -> Tuple[Dict[str, float], np.ndarray, float, float]:
    """Tune weight decay on validation set, then measure pure single-model training and inference time."""
    alpha_candidates = [0.01, 0.1, 1.0]
    
    best_val_mse = float('inf')
    best_alpha = 0.1
    
    # 1. Regularization tuning on validation set (un-timed offline tuning phase)
    for alpha in alpha_candidates:
        model = MLPRegressor(
            hidden_layer_sizes=(128, 64),
            activation='relu',
            solver='adam',
            alpha=alpha,
            batch_size=32,
            learning_rate_init=0.001,
            max_iter=200,
            early_stopping=True,
            n_iter_no_change=10,
            validation_fraction=0.1,
            random_state=seed
        )
        model.fit(X_tr, y_tr)
        val_preds = model.predict(X_val)
        val_mse = mean_squared_error(y_val, val_preds)
        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_alpha = alpha
            
    # 2. Measure pure single-model training latency of the optimal configuration
    final_model = MLPRegressor(
        hidden_layer_sizes=(128, 64),
        activation='relu',
        solver='adam',
        alpha=best_alpha,
        batch_size=32,
        learning_rate_init=0.001,
        max_iter=200,
        early_stopping=True,
        n_iter_no_change=10,
        validation_fraction=0.1,
        random_state=seed
    )
    start_train = time.time()
    final_model.fit(X_tr, y_tr)
    train_time = time.time() - start_train
    
    # 3. Measure pure inference latency on the test partition
    start_infer = time.time()
    y_pred_s = final_model.predict(X_te)
    infer_time = time.time() - start_infer
    
    y_pred = y_scaler.inverse_transform(y_pred_s.reshape(-1, 1)).flatten()
    metrics = calculate_regression_metrics(y_te, y_pred)
    metrics["runtime_sec"] = float(train_time)
    metrics["infer_time_ms"] = float(infer_time * 1000.0)
    metrics["infer_per_mol_ms"] = float((infer_time * 1000.0) / len(X_te))
    return metrics, y_pred, train_time, infer_time


# =====================================================================
# 5. Academic Plotting Module
# =====================================================================
def plot_baseline_evaluations(df_summary: pd.DataFrame, last_runs: Dict[str, Any], fig_dir: str):
    r2_min = df_summary["R2_mean"].min()
    r2_ymin = r2_min * 1.5 if r2_min < 0 else 0.0

    # -------------------------------------------------------------
    # Figure 1: Predictive Performance (R2 and RMSE)
    # -------------------------------------------------------------
    plot_dual_bar_comparison(
        df_summary,
        "Dataset",
        "Model",
        y_cols=["R2_mean", "RMSE_mean"],
        titles=["(a) Predictive Accuracy (Test R2 Score)", "(b) Residual Error (Test RMSE)"],
        ylabels=["Mean R2 Score (Higher is Better)", "Mean RMSE (Lower is Better)"],
        palette="deep",
        figsize=(14, 5),
        edgecolor="k",
        add_labels=True,
        label_format=".3f",
        ylims=[(r2_ymin, max(0.85, df_summary["R2_mean"].max() * 1.15)), None],
        suptitle="Benchmark Comparison: Tuned Classical ML (SVM) and Regularized DL (DNN)",
        output_path=os.path.join(fig_dir, "fig1_baseline_performance_comparison"),
    )

    # -------------------------------------------------------------
    # Figure 2: Pure Computational Training Overhead (Seconds)
    # -------------------------------------------------------------
    plot_bar_comparison(
        df_summary,
        "Dataset",
        "Train_Time_mean",
        "Model",
        title="Pure Model Training Overhead per Run (Pure CPU Execution)",
        ylabel="Mean Training Time (seconds)",
        xlabel="Benchmark Dataset",
        palette="Set2",
        figsize=(10, 5),
        edgecolor="k",
        add_labels=True,
        label_format=".2f",
        output_path=os.path.join(fig_dir, "fig2_baseline_training_time"),
    )

    # -------------------------------------------------------------
    # Figure 3: Pure Inference Latency on Test Partition (Milliseconds)
    # -------------------------------------------------------------
    plot_bar_comparison(
        df_summary,
        "Dataset",
        "Infer_Time_ms_mean",
        "Model",
        title="Pure Inference Latency per Test Partition (Pure CPU Execution)",
        ylabel="Mean Inference Latency (milliseconds)",
        xlabel="Benchmark Dataset",
        palette="pastel",
        figsize=(10, 5),
        edgecolor="k",
        add_labels=True,
        label_format=".2f",
        output_path=os.path.join(fig_dir, "fig3_baseline_inference_latency"),
    )

    # -------------------------------------------------------------
    # Figure 4a-4c: Parity Scatter Plots on All Datasets
    # -------------------------------------------------------------
    for dataset_key in df_summary["Dataset"].unique():
        d_key = str(dataset_key).lower()
        if d_key not in last_runs:
            continue

        models = list(last_runs[d_key].keys())
        panels = []
        for m in models:
            panels.append({
                "y_true": last_runs[d_key][m]["y_true"],
                "y_pred": last_runs[d_key][m]["y_pred"],
                "title": m.upper(),
            })

        plot_parity_panels(
            panels,
            suptitle=f"Parity Plots: Generalization Fit on {d_key.upper()} Test Partition",
            output_path=os.path.join(fig_dir, f"fig4_baseline_parity_plots_{d_key}"),
            figsize_per_panel=(5.5, 5),
            point_size=35,
        )


# =====================================================================
# 6. Main Execution Flow
# =====================================================================
def main():
    args = parse_args()
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(args.output_dir, "baselines", timestamp)
    os.makedirs(output_dir, exist_ok=True)
    
    print("=" * 70)
    print("STARTING CLASSICAL ML & DEEP LEARNING BASELINE BENCHMARK (PURE CPU)")
    print(f"   Datasets        : {[d.upper() for d in args.datasets]}")
    print(f"   Models Evaluated: {[m.upper() for m in args.models]}")
    print(f"   Iterations      : {args.iterations} Seeded Runs per Dataset")
    print(f"   Output Directory: {output_dir}")
    print("=" * 70)

    all_results = {}
    last_runs_master = {}
    summary_rows = []

    for dataset in args.datasets:
        d_key = dataset.lower().strip()
        print(f"\n=======================================================")
        print(f"BENCHMARKING DATASET: {d_key.upper()}")
        print(f"=======================================================")
        
        smiles_list, targets = load_and_clean_dataset(d_key, data_dir=args.data_dir)
        print(f"Loaded {len(smiles_list)} valid molecules.")
        
        print("Computing 2048-bit Morgan Fingerprints (ECFP4)...")
        t0_fp = time.time()
        ecfp4_features = compute_ecfp4_fingerprints(smiles_list, n_bits=2048)
        print(f"ECFP4 calculation complete in {time.time() - t0_fp:.2f}s. Shape: {ecfp4_features.shape}")
        
        dataset_results = {}
        last_runs_master[d_key] = {}
        
        for model_key in args.models:
            print(f"\n--- Evaluating Model: {model_key.upper()} on {d_key.upper()} ({args.iterations} Runs) ---")
            metrics_history = []
            
            for run_idx in range(args.iterations):
                seed = 42 + run_idx * 100
                np.random.seed(seed)
                
                # Scaffold Split: 80% Train / 10% Valid / 10% Test
                X_tr, X_val, X_te, y_tr, y_val, y_te = scaffold_split(
                    smiles_list, targets, data_HV=ecfp4_features,
                    frac_train=0.8, frac_valid=0.1, frac_test=0.1,
                    random_state=seed
                )
                
                # Target Standardization
                y_scaler = StandardScaler()
                y_tr_s = y_scaler.fit_transform(np.asarray(y_tr).reshape(-1, 1)).flatten()
                y_val_s = y_scaler.transform(np.asarray(y_val).reshape(-1, 1)).flatten()
                y_te_true = np.asarray(y_te, dtype=np.float64).flatten()
                
                # Model evaluation with separate single-fit training and inference timings
                if model_key == "svm":
                    run_m, y_pred, t_train, t_infer = train_evaluate_svm(
                        X_tr, y_tr_s, X_val, y_val_s, X_te, y_te_true, y_scaler
                    )
                elif model_key == "dnn":
                    run_m, y_pred, t_train, t_infer = train_evaluate_dnn(
                        X_tr, y_tr_s, X_val, y_val_s, X_te, y_te_true, y_scaler, seed=seed
                    )
                    
                metrics_history.append(run_m)
                print(f"  [Run {run_idx+1:02d}] R2: {run_m['r2']:7.4f} | RMSE: {run_m['rmse']:7.4f} | Train: {t_train:5.2f}s | Infer: {t_infer*1000.0:6.2f}ms")
                
                if run_idx == args.iterations - 1:
                    last_runs_master[d_key][model_key] = {"y_true": y_te_true, "y_pred": y_pred}
                    
            summary = aggregate_seeded_runs(metrics_history)
            dataset_results[model_key] = summary
            
            summary_rows.append({
                "Dataset": d_key.upper(),
                "Model": model_key.upper(),
                "R2_mean": summary.get("r2_mean", 0.0),
                "R2_std": summary.get("r2_std", 0.0),
                "RMSE_mean": summary.get("rmse_mean", 0.0),
                "RMSE_std": summary.get("rmse_std", 0.0),
                "MAE_mean": summary.get("mae_mean", 0.0),
                "MAE_std": summary.get("mae_std", 0.0),
                "Train_Time_mean": summary.get("runtime_sec_mean", 0.0),
                "Train_Time_std": summary.get("runtime_sec_std", 0.0),
                "Infer_Time_ms_mean": summary.get("infer_time_ms_mean", 0.0),
                "Infer_Time_ms_std": summary.get("infer_time_ms_std", 0.0),
                "Infer_Per_Mol_ms_mean": summary.get("infer_per_mol_ms_mean", 0.0),
                "Infer_Per_Mol_ms_std": summary.get("infer_per_mol_ms_std", 0.0)
            })
            
            print("\n" + format_metrics_summary(summary, model_name=model_key.upper(), dataset_name=d_key.upper()) + "\n")
            
        all_results[d_key] = dataset_results

    # 1. Save structured metrics JSON
    json_path = os.path.join(output_dir, "results.json")
    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=4, cls=NpEncoder)
        
    # 2. Save flat CSV table
    df_summary = pd.DataFrame(summary_rows)
    csv_path = os.path.join(output_dir, "results.csv")
    df_summary.to_csv(csv_path, index=False)
    print(f"Results successfully saved to:\n  -> {json_path}\n  -> {csv_path}")

    # 3. Generate all figures
    print(f"\nGenerating publication-quality baseline figures into: {output_dir}...")
    plot_baseline_evaluations(df_summary, last_runs_master, output_dir)
    print("All 6 Figures generated successfully:")
    print("  1. fig1_baseline_performance_comparison.png (R2 & RMSE Accuracy)")
    print("  2. fig2_baseline_training_time.png (Pure Single-Model Training Overhead in Seconds)")
    print("  3. fig3_baseline_inference_latency.png (Pure Inference Latency in Milliseconds)")
    print("  4. fig4_baseline_parity_plots_esol.png (Ground Truth vs Prediction | ESOL)")
    print("  5. fig4_baseline_parity_plots_freesolv.png (Ground Truth vs Prediction | FreeSolv)")
    print("  6. fig4_baseline_parity_plots_lipophilicity.png (Ground Truth vs Prediction | Lipophilicity)")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()